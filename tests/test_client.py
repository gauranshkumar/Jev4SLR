import json
from decimal import Decimal

import httpx
import pytest

from jev_screening import client

REQUEST = b'{"model":"typesafe/jev-1.14","state":"article","questions":{}}'


def submit():
    return client.submit(REQUEST, model=client.DEFAULT_MODEL, timeout=12.5,
                         api_key=client.read_api_key())


def test_submits_authenticated_decisions_request_and_preserves_response(mock_openrouter, api_body):
    answer = {"type": "choice", "choice": "EXCLUDE", "probabilities": {"INCLUDE": 0.12, "EXCLUDE": 0.88},
              "confidence": 0.85}
    raw = (json.dumps(api_body(answer), indent=4) + "\n").encode()
    calls = []

    def handler(request):
        calls.append(request)
        assert request.method == "POST"
        assert str(request.url) == "https://openrouter.ai/api/alpha/decisions"
        assert request.content == REQUEST
        assert request.headers["authorization"] == "Bearer " + client.read_api_key()
        assert request.headers["content-type"] == "application/json"
        assert request.extensions["timeout"]["read"] == 12.5
        return httpx.Response(200, content=raw)

    mock_openrouter(handler)
    exchange = submit()
    assert len(calls) == 1
    assert exchange.error is None
    assert exchange.answers == json.loads(raw, parse_float=Decimal)["answers"]
    assert exchange.response_json == raw
    assert exchange.metadata == {
        "model_returned": "typesafe/jev-1.14-20261014", "provider": "TypeSafe",
        "response_id": "gen-dec-mocked", "input_tokens": 475, "output_tokens": 0,
        "cost_usd": Decimal("0.00001995"),
    }
    assert exchange.http_status == 200
    assert exchange.latency_ms >= 0


def test_missing_credentials_do_not_send_request(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", " \t ")
    exchange = submit()
    assert "OPENROUTER_API_KEY" in exchange.error
    assert exchange.latency_ms is None
    assert exchange.http_status is None
    assert json.loads(exchange.response_json) is None


def test_client_rejects_unversioned_model(mock_openrouter):
    mock_openrouter(lambda request: pytest.fail("Client sent an unversioned model request"))
    exchange = client.submit(REQUEST, model="typesafe/jev-latest", timeout=30,
                             api_key=client.read_api_key())
    assert "versioned Jev model" in exchange.error


@pytest.mark.parametrize("error_type, message", [
    (httpx.ConnectError, "ConnectError"),
    (httpx.ReadTimeout, "timed out"),
])
def test_network_diagnostics_omit_exception_contents(mock_openrouter, error_type, message):
    def handler(request):
        raise error_type(request.headers["authorization"], request=request)

    mock_openrouter(handler)
    exchange = submit()
    assert message in exchange.error
    assert client.read_api_key() not in exchange.error
    assert exchange.latency_ms >= 0
    assert exchange.answers == {}
    assert json.loads(exchange.response_json) is None


@pytest.mark.parametrize("status", [307, 503])
def test_http_failure_preserves_body_without_following_redirects(mock_openrouter, status):
    requests = []
    raw = b'{"error":{"code":503,"message":"Service unavailable"}}'

    def handler(request):
        requests.append(request)
        return httpx.Response(status, content=raw, headers={"Location": "https://example.test"})

    mock_openrouter(handler)
    exchange = submit()
    assert len(requests) == 1
    assert exchange.error == f"OpenRouter returned HTTP {status}."
    assert exchange.http_status == status
    assert exchange.response_json == raw
    assert exchange.answers == {}


@pytest.mark.parametrize("raw, text", [
    (b'<html>bad gateway</html>', "valid, unambiguous JSON"),
    (b'{"answers":{"screening":{"noul": NaN}}}', "valid, unambiguous JSON"),
    (b'{"answers": {"screening":{"noul":0.2,"noul":0.8}}}', "valid, unambiguous JSON"),
    (b'null', "Response must be a JSON object"),
    (b'{"answers":[]}', "answers must be a JSON object"),
    (b'{"error":{"code":500,"message":"Upstream error"},"answers":{}}', "API error"),
    (b'{"answers":{},"model":3}', "model must be a nonempty string"),
    (b'{"answers":{},"id":"\\ud800"}', "id must be valid Unicode text"),
    (b'{"answers":{},"usage":[]}', "usage must be a JSON object"),
    (b'{"answers":{},"usage":{"input_tokens":true}}', "input_tokens must be a nonnegative integer"),
    (b'{"answers":{},"usage":{"output_tokens":-1}}', "output_tokens must be a nonnegative integer"),
    (b'{"answers":{},"usage":{"cost":"0.01"}}', "usage.cost must be a JSON number"),
    (b'{"answers":{},"usage":{"cost":-0.01}}', "usage.cost must be nonnegative"),
])
def test_invalid_response_envelope(mock_openrouter, raw, text):
    mock_openrouter(lambda request: httpx.Response(200, content=raw))
    exchange = submit()
    assert text in exchange.error
    assert exchange.answers == {}
    if "unambiguous" in text:
        assert json.loads(exchange.response_json) == {"http_status": 200, "body_text": raw.decode()}
    else:
        assert exchange.response_json == raw


def test_returned_model_must_match_requested_version(mock_openrouter, api_body):
    body = api_body({"type": "noul", "noul": 0.87})
    mock_openrouter(lambda request: httpx.Response(200, json=body))
    for returned, accepted in (
        ("typesafe/jev-1.14", True),
        ("typesafe/jev-1.14-20261014", True),
        ("typesafe/jev-1.13-20260917", False),
        ("typesafe/jev-1.140", False),
        ("typesafe/jev-latest", False),
        ("openai/gpt-example", False),
    ):
        body["model"] = returned
        exchange = submit()
        assert exchange.metadata["model_returned"] == returned
        assert (exchange.error is None) == accepted, returned
        assert bool(exchange.answers) == accepted, returned


KEV_RUN = "jaredpalmer/kev-4b@" + "a" * 40


def kev_body(answer, model=KEV_RUN):
    # Kev's System One envelope: no body ID or provider, four-decimal probabilities, model time in ms.
    return {"model": model, "answers": {"screening": answer},
            "usage": {"input_tokens": 312, "output_tokens": 0}, "latency_ms": 18.1}


def test_kev_backend_posts_to_the_configured_server_with_the_job_key(mock_openrouter, monkeypatch):
    monkeypatch.setenv("KEV_BASE_URL", "http://gpu-node:8123/")
    monkeypatch.setenv("KEV_API_KEY", "job-local-kev-key")
    request = json.dumps({"model": KEV_RUN, "state": "article", "questions": {}}).encode()
    answer = {"type": "choice", "choice": "EXCLUDE", "confidence": 0.7532,
              "probabilities": {"INCLUDE": 0.1234, "EXCLUDE": 0.8766}}

    def handler(sent):
        assert sent.method == "POST" and str(sent.url) == "http://gpu-node:8123/v1/systemone"
        assert sent.headers["authorization"] == "Bearer job-local-kev-key"
        assert sent.content == request
        return httpx.Response(200, json=kev_body(answer), headers={"x-typesafe-request-id": "req-123"})

    mock_openrouter(handler)
    backend = client.kev_backend()
    exchange = client.submit(request, model=KEV_RUN, timeout=5, backend=backend,
                             api_key=client.read_api_key(backend.key_variable))
    assert exchange.error is None
    assert exchange.metadata == {"model_returned": KEV_RUN, "response_id": "req-123",
                                 "input_tokens": 312, "output_tokens": 0}
    assert exchange.answers["screening"]["probabilities"] == {"INCLUDE": Decimal("0.1234"), "EXCLUDE": Decimal("0.8766")}


def test_kev_backend_sends_no_credential_to_an_open_server(mock_openrouter):
    def handler(sent):
        assert str(sent.url) == "http://127.0.0.1:8009/v1/systemone"
        assert "authorization" not in sent.headers
        return httpx.Response(200, json=kev_body({"type": "noul", "noul": 0.25}))

    mock_openrouter(handler)
    exchange = client.submit(REQUEST, model=KEV_RUN, timeout=5, backend=client.kev_backend())
    assert exchange.error is None and exchange.answers["screening"]["noul"] == Decimal("0.25")


@pytest.mark.parametrize("model", ["jaredpalmer/kev-4b", "jaredpalmer/kev-4b@v1.0", "jaredpalmer/kev-4b@139fdd94",
                                   "kev-latest", "jev-latest", client.DEFAULT_MODEL])
def test_kev_backend_requires_a_run_pinned_to_a_full_commit(mock_openrouter, model):
    mock_openrouter(lambda request: pytest.fail("Client sent an unpinned Kev request"))
    exchange = client.submit(REQUEST, model=model, timeout=5, backend=client.kev_backend())
    assert "pinned Kev run" in exchange.error


def test_openrouter_rejects_kev_runs(mock_openrouter):
    mock_openrouter(lambda request: pytest.fail("Client sent a Kev run to OpenRouter"))
    exchange = client.submit(REQUEST, model=KEV_RUN, timeout=5, api_key=client.read_api_key())
    assert "versioned Jev model" in exchange.error


def test_kev_reports_a_different_returned_model(mock_openrouter):
    mock_openrouter(lambda request: httpx.Response(200, json=kev_body({"type": "noul", "noul": 0.5}, "kev-latest")))
    exchange = client.submit(REQUEST, model=KEV_RUN, timeout=5, backend=client.kev_backend())
    assert exchange.error == "Kev returned a different model than requested."


@pytest.mark.parametrize("url", ["gpu-node:8009", "ftp://gpu-node", "http://", "http://node:8009/?debug=1"])
def test_kev_server_url_must_be_an_http_server(url):
    with pytest.raises(ValueError, match="KEV_BASE_URL"):
        client.kev_backend(url)


def test_kev_model_card_confirms_the_loaded_run(mock_openrouter, monkeypatch):
    monkeypatch.setenv("KEV_API_KEY", "job-local-kev-key")
    cards = [{"name": name, "run": KEV_RUN, "device": "cuda", "dtype": "bf16", "temperature": 2.41}
             for name in ("kev-latest", "jev-latest")]

    def handler(sent):
        assert sent.method == "GET" and str(sent.url) == "http://127.0.0.1:8009/v1/models"
        assert sent.headers["authorization"] == "Bearer job-local-kev-key"
        return httpx.Response(200, json={"models": cards})

    mock_openrouter(handler)
    backend = client.kev_backend()
    key = client.read_api_key(backend.key_variable)
    assert client.kev_model_card(backend, KEV_RUN, timeout=5, api_key=key) == {
        "run": KEV_RUN, "device": "cuda", "dtype": "bf16", "temperature": 2.41}
    with pytest.raises(ValueError, match=f"Kev serves {KEV_RUN}, not the requested"):
        client.kev_model_card(backend, "jaredpalmer/kev-9b@" + "b" * 40, timeout=5, api_key=key)


@pytest.mark.parametrize("respond, error", [
    (lambda sent: httpx.Response(401, json={"detail": sent.headers["authorization"]}), "HTTP 401"),
    (lambda sent: httpx.Response(200, text="<html>"), "unexpected /v1/models"),
    (lambda sent: httpx.Response(200, json={"models": [{"name": "kev-latest"}]}), "unexpected /v1/models"),
    (lambda sent: httpx.Response(200, json={"models": []}), "serves no run"),
])
def test_kev_model_card_rejects_unusable_server_responses(mock_openrouter, monkeypatch, respond, error):
    monkeypatch.setenv("KEV_API_KEY", "wrong-kev-key")
    mock_openrouter(respond)
    with pytest.raises(ValueError, match=error) as exc:
        client.kev_model_card(client.kev_backend(), KEV_RUN, timeout=5, api_key="wrong-kev-key")
    assert "wrong-kev-key" not in str(exc.value)


def test_kev_model_card_reports_an_unreachable_server(mock_openrouter):
    def handler(sent):
        raise httpx.ConnectError("refused", request=sent)

    mock_openrouter(handler)
    with pytest.raises(ValueError, match="Kev is not reachable at http://127.0.0.1:8009"):
        client.kev_model_card(client.kev_backend(), KEV_RUN, timeout=5)
