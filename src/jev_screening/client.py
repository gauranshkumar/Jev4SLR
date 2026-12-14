"""Decisions transport for OpenRouter Jev and self-hosted Kev, evidence capture, and envelope validation."""

import json
import os
import re
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from time import perf_counter

import httpx

from .schemas import ResponseError, response_metadata, response_object

ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_MODEL = "typesafe/jev-1.14"
DEFAULT_TIMEOUT = 30.0
VERSIONED_MODEL = re.compile(r"typesafe/jev-[0-9]+\.[0-9]+(?:\.[0-9]+)?(?:-[0-9]{8})?")
# Kev serves any requested name, so the request pins the Hugging Face run and its full commit.
KEV_MODEL = re.compile(r"jaredpalmer/kev-[0-9]+(?:\.[0-9]+)?b@[0-9a-f]{40}")
JSON_STRING = re.compile(rb'"(?:\\.|[^"\\])*"')
API_KEY_VARIABLE = "OPENROUTER_API_KEY"
KEV_URL_VARIABLE = "KEV_BASE_URL"
KEV_KEY_VARIABLE = "KEV_API_KEY"
DEFAULT_KEV_URL = "http://127.0.0.1:8009"
KEV_PATH = "/v1/systemone"
KEV_MODELS_PATH = "/v1/models"
KEV_REQUEST_ID = "x-typesafe-request-id"
CACHE_HEADERS = ("x-openrouter-cache-status", "x-openrouter-cache-age", "x-openrouter-cache-ttl",
                 "x-openrouter-cache-source-id", "cf-cache-status", "x-cache")


@dataclass(frozen=True)
class Backend:
    name: str
    label: str
    endpoint: str
    model: re.Pattern
    key_variable: str
    key_required: bool = True
    model_hint: str = "a versioned Jev model"

    @property
    def base_url(self) -> str:
        return self.endpoint.removesuffix(KEV_PATH)


OPENROUTER = Backend("openrouter", "OpenRouter", ENDPOINT, VERSIONED_MODEL, API_KEY_VARIABLE)


def kev_backend(base_url: str | None = None) -> Backend:
    url = (base_url if base_url is not None else os.environ.get(KEV_URL_VARIABLE, "")).strip() or DEFAULT_KEV_URL
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, TypeError):
        parsed = None
    if parsed is None or parsed.scheme not in ("http", "https") or not parsed.host or parsed.query or parsed.fragment:
        raise ValueError(f"{KEV_URL_VARIABLE} must be an http(s) server URL such as {DEFAULT_KEV_URL}.")
    return Backend("kev", "Kev", url.rstrip("/") + KEV_PATH, KEV_MODEL, KEV_KEY_VARIABLE, key_required=False,
                   model_hint="a pinned Kev run such as jaredpalmer/kev-4b@<40-character commit>")


@dataclass(frozen=True)
class RequestTiming:
    started: float
    ended: float
    started_utc: str
    ended_utc: str
    sending: float | None = None


@dataclass
class Exchange:
    response_json: bytes = b"null\n"
    http_status: int | None = None
    latency_ms: float | None = None
    metadata: dict = field(default_factory=dict)
    answers: dict = field(default_factory=dict)
    error: str | None = None
    retryable: bool = False
    cache_headers: dict[str, str] = field(default_factory=dict)
    timing: RequestTiming | None = None
    retry_after_seconds: float | None = None
    timed_out: bool = False


def read_api_key(variable: str = API_KEY_VARIABLE) -> str:
    return os.environ.get(variable, "").strip()


def credential_error(api_key: str, backend: Backend = OPENROUTER) -> str | None:
    if not api_key:
        # A Kev server started without KEV_API_KEY accepts unauthenticated requests.
        return f"Set {backend.key_variable} before calling {backend.label}." if backend.key_required else None
    if not re.fullmatch(r"[!-~]+", api_key):
        return f"{backend.key_variable} contains invalid characters."
    return None


def _matches_requested_model(requested: str, returned: str) -> bool:
    if returned == requested:
        return True
    if re.search(r"-[0-9]{8}$", requested):
        return False
    # OpenRouter can append the build date to the requested version.
    return re.fullmatch(re.escape(requested) + r"-[0-9]{8}", returned) is not None


def _without_credentials(body: bytes, api_key: str) -> bytes:
    key = api_key.encode("ascii")

    def redact_string(match: re.Match) -> bytes:
        literal = match.group()
        if b"\\" in literal:
            try:
                value = json.loads(literal)
            except ValueError:
                return literal
            if api_key in value:
                value = value.replace(f"Bearer {api_key}", "[REDACTED]")
                return json.dumps(value.replace(api_key, "[REDACTED]")).encode("ascii")
        return literal

    # An API error can echo the credential, including as an escaped JSON string.
    if b"\\" in body:
        body = JSON_STRING.sub(redact_string, body)
    return body.replace(b"Bearer " + key, b"[REDACTED]").replace(key, b"[REDACTED]")


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate JSON field")
    return value


def _reject_constant(value: str) -> None:
    raise ValueError("nonstandard JSON number")


def retry_after_seconds(value: str | None, *, now: datetime | None = None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    try:
        if re.fullmatch(r"[0-9]+", value):
            return float(int(value))
        deadline = parsedate_to_datetime(value)
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        return max(0.0, (deadline - (now or datetime.now(timezone.utc))).total_seconds())
    except (OverflowError, ValueError, TypeError):
        return None


def connection_pool(timeout: float, transport: httpx.MockTransport | None, *, size: int | None = None) -> httpx.Client:
    options = {} if transport is None else {"transport": transport, "trust_env": False}
    if size is not None:
        options["limits"] = httpx.Limits(max_connections=size, max_keepalive_connections=size)
    return httpx.Client(follow_redirects=False, timeout=timeout, **options)


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def kev_model_card(backend: Backend, model: str, *, timeout: float, api_key: str = "") -> dict:
    """Return the served Kev model card after checking that it loaded the requested run."""
    if error := credential_error(api_key, backend):
        raise ValueError(error)
    with connection_pool(timeout, None) as http:
        try:
            response = http.get(backend.base_url + KEV_MODELS_PATH, headers=_auth_headers(api_key))
        except httpx.RequestError as exc:
            raise ValueError(f"Kev is not reachable at {backend.base_url} ({type(exc).__name__}).") from None
    if response.status_code != 200:
        raise ValueError(f"Kev returned HTTP {response.status_code} for {KEV_MODELS_PATH}.")
    try:
        cards = response.json()["models"]
        runs = {card["run"] for card in cards}
    except (ValueError, KeyError, TypeError):
        raise ValueError(f"Kev returned an unexpected {KEV_MODELS_PATH} response.") from None
    if runs != {model}:
        raise ValueError(f"Kev serves {', '.join(sorted(map(str, runs))) or 'no run'}, not the requested {model}.")
    return {key: value for key, value in cards[0].items() if key != "name"}


def submit(request_json: bytes, *, model: str, timeout: float, api_key: str = "",
           transport: httpx.MockTransport | None = None, connection: httpx.Client | None = None,
           backend: Backend = OPENROUTER) -> Exchange:
    label = backend.label
    if not backend.model.fullmatch(model):
        return Exchange(error=f"The {label} request must use {backend.model_hint}.")
    headers = {"Content-Type": "application/json"}
    if transport is None:
        if error := credential_error(api_key, backend):
            return Exchange(error=error)
        headers.update(_auth_headers(api_key))

    exchange = Exchange()
    with (connection_pool(timeout, transport) if connection is None else nullcontext(connection)) as client:
        request = client.build_request("POST", backend.endpoint, headers=headers, content=request_json, timeout=timeout)
        # Reusing a socket must not propagate response cookies to another article.
        request.headers.pop("cookie", None)
        sending = None

        def trace(event: str, info: dict) -> None:
            nonlocal sending
            if sending is None and event in ("http11.send_request_headers.started", "http2.send_request_headers.started"):
                sending = perf_counter()

        if transport is None:
            request.extensions["trace"] = trace
        started_utc = datetime.now(timezone.utc).isoformat()
        started = perf_counter()
        try:
            response = client.send(request)
        except httpx.TimeoutException:
            exchange.error = f"{label} request timed out."
            exchange.retryable = exchange.timed_out = True
        except httpx.RequestError as exc:
            exchange.error = f"{label} request failed ({type(exc).__name__})."
            exchange.retryable = isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError))
        ended = perf_counter()
        exchange.timing = RequestTiming(started, ended, started_utc, datetime.now(timezone.utc).isoformat(), sending)
        exchange.latency_ms = (ended - started) * 1000
    if exchange.error:
        return exchange

    raw = _without_credentials(response.content, api_key) if api_key.isascii() and api_key else response.content
    cache_headers = {name: response.headers[name] for name in CACHE_HEADERS if name in response.headers}
    if api_key:
        cache_headers = {name: value.replace(api_key, "[REDACTED]") for name, value in cache_headers.items()}
    exchange.response_json = raw
    exchange.http_status = response.status_code
    exchange.cache_headers = cache_headers
    if exchange.http_status == 429:
        exchange.retry_after_seconds = retry_after_seconds(response.headers.get("retry-after"))
    try:
        body = json.loads(raw.decode("utf-8-sig"), parse_float=Decimal,
                          parse_constant=_reject_constant, object_pairs_hook=_unique_fields)
    except (ValueError, InvalidOperation, RecursionError):
        # Keep an inspectable JSON artifact even when the host sends HTML or broken JSON.
        exchange.response_json = json.dumps({
            "http_status": response.status_code,
            "body_text": raw.decode("utf-8", errors="replace"),
        }).encode("ascii") + b"\n"
        body = None
        exchange.error = f"{label} response is not valid, unambiguous JSON."

    if not response.is_success:
        exchange.error = f"{label} returned HTTP {response.status_code}."
        exchange.retryable = response.status_code in (408, 429, 500, 502, 503, 504, 524, 529)
    if exchange.error:
        return exchange

    try:
        body = response_object(body, "Response")
        if body.get("error") is not None:
            raise ResponseError(f"{label} returned an API error in the response body.")
        exchange.metadata = response_metadata(body)
        request_id = response.headers.get(KEV_REQUEST_ID, "").strip()
        if backend is not OPENROUTER and request_id and "response_id" not in exchange.metadata:
            # Kev identifies each response by header rather than by a body ID.
            exchange.metadata["response_id"] = request_id
        returned = exchange.metadata.get("model_returned")
        if returned is not None and not _matches_requested_model(model, returned):
            raise ResponseError(f"{label} returned a different model than requested.")
        exchange.answers = response_object(body.get("answers"), "answers")
    except ResponseError as exc:
        exchange.error = str(exc)
    return exchange
