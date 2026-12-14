import csv
import hashlib
import json
from datetime import datetime, timezone
from uuid import UUID

import httpx
import pytest

from jev_screening import client
from jev_screening.cli import main

PROTOCOL = "Screen `title` / `abstract`.\r\n  Préférer la rétention.\r\n".encode("utf-8")


@pytest.fixture
def invocation(tmp_path):
    protocol = tmp_path / "protocol.txt"
    protocol.write_bytes(PROTOCOL)
    output = tmp_path / "run"
    args = ["screen", "--article-id", "SYN-001", "--title", "Épreuve", "--abstract", "A synthetic abstract",
            "--protocol", str(protocol), "--primitive", "noul", "--output", str(output)]
    return args, protocol, output


def read_row(output):
    with (output / "result.csv").open(encoding="utf-8", newline="") as file:
        row, = csv.DictReader(file)
    return row


def test_dry_run_without_key_network_or_output(invocation, capsys, monkeypatch):
    args, _, output = invocation

    def unexpected_client(**kwargs):
        pytest.fail("Dry run constructed an HTTP client")

    monkeypatch.setattr(httpx, "Client", unexpected_client)
    assert main([*args, "--dry-run"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["model"] == "typesafe/jev-1.14"
    assert payload["state"] == {"title": "Épreuve", "abstract": "A synthetic abstract"}
    assert payload["questions"]["screening"]["type"] == "noul"
    assert payload["questions"]["screening"]["instructions"].encode("utf-8") == PROTOCOL
    assert not output.exists()


def test_dry_run_accepts_no_output_and_an_explicit_version(invocation, capsys):
    args, _, _ = invocation
    assert main([*args[:-2], "--dry-run", "--model", "typesafe/jev-1.13"]) == 0
    assert json.loads(capsys.readouterr().out)["model"] == "typesafe/jev-1.13"


@pytest.mark.parametrize("option, values, error", [
    ("--threshold", ("abc", "NaN", "1.01", "-0.1"), "between 0 and 1"),
    ("--timeout", ("abc", "inf", "0"), "finite positive"),
    ("--model", ("typesafe/jev-latest", "typesafe/jev-1.14:free"), "versioned Jev ID"),
    ("--primitive", ("score",), "invalid choice"),
    ("--title", (" ",), "must contain text"),
])
def test_cli_validates_arguments(invocation, capsys, option, values, error):
    args, _, output = invocation
    for value in values:
        with pytest.raises(SystemExit) as exc:
            main([*args, option, value])
        assert exc.value.code == 2, (option, value)
        assert error in capsys.readouterr().err, (option, value)
        assert not output.exists()


def test_api_attempt_requires_output(invocation, capsys):
    args, _, _ = invocation
    with pytest.raises(SystemExit) as exc:
        main(args[:-2])
    assert exc.value.code == 2
    assert "--output is required" in capsys.readouterr().err


@pytest.mark.parametrize("body, error", [
    (None, "could not read"), (b"\xff", "UTF-8"), (b" \r\n", "must contain screening instructions"),
    (b"\xef\xbb\xbf", "must contain screening instructions"),
])
def test_unreadable_or_empty_protocol(invocation, capsys, body, error):
    args, protocol, output = invocation
    if body is None:
        protocol.unlink()
    else:
        protocol.write_bytes(body)
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert error in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("primitive, answer, native, confidence, native_noul, decision", [
    ("noul", {"type": "noul", "noul": 0.5, "confidence": 0.88}, "", "", "0.5", "INCLUDE"),
    ("choice", {"type": "choice", "choice": "EXCLUDE", "confidence": 0.1,
                "probabilities": {"INCLUDE": 0.5, "EXCLUDE": 0.5}}, "EXCLUDE", "0.1", "", "INCLUDE"),
])
def test_persists_and_displays_result(invocation, mock_openrouter, api_body, capsys,
                                      primitive, answer, native, confidence, native_noul, decision):
    args, protocol, output = invocation
    raw = json.dumps(api_body(answer)).encode()
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, content=raw)

    mock_openrouter(handler)
    assert main([*args, "--primitive", primitive]) == 0
    assert len(requests) == 1
    assert (output / "request.json").read_bytes() == requests[0].content
    assert (output / "response.json").read_bytes() == raw
    row = read_row(output)
    assert row["status"] == "ok" and row["error_message"] == ""
    assert row["article_id"] == "SYN-001"
    assert str(UUID(row["run_id"])) == row["run_id"]
    assert datetime.fromisoformat(row["timestamp_utc"]).tzinfo == timezone.utc
    assert row["protocol_sha256"] == hashlib.sha256(PROTOCOL).hexdigest()
    assert row["protocol_file"] == protocol.name
    assert row["model_requested"] == "typesafe/jev-1.14"
    assert row["model_returned"] == "typesafe/jev-1.14-20261014"
    assert row["provider"] == "TypeSafe"
    assert row["threshold"] == row["probability_include"] == row["probability_exclude"] == "0.5"
    assert row["primitive"] == primitive
    assert row["native_noul"] == native_noul
    assert row["native_choice"] == native
    assert row["native_confidence"] == confidence
    assert row["decision"] == decision
    assert row["input_tokens"] == "475" and row["output_tokens"] == "0"
    assert float(row["cost_usd"]) == 0.00001995
    assert float(row["latency_ms"]) >= 0
    assert row["http_status"] == "200"
    captured = capsys.readouterr()
    assert f"SYN-001: {decision}" in captured.out
    assert captured.err == ""
    if native:
        assert f"Native Choice: {native}" in captured.out
    for artifact in output.iterdir():
        assert client.read_api_key().encode() not in artifact.read_bytes()
        assert b"Authorization" not in artifact.read_bytes()


def test_unavailable_metadata_stays_blank(invocation, mock_openrouter):
    args, _, output = invocation
    mock_openrouter(lambda request: httpx.Response(200, json={
        "answers": {"screening": {"type": "noul", "noul": 0.73}},
        "model": None, "usage": {"input_tokens": None},
    }))
    assert main(args) == 0
    row = read_row(output)
    assert row["decision"] == "INCLUDE"
    for field in ("model_returned", "input_tokens", "output_tokens", "cost_usd", "response_id", "provider"):
        assert row[field] == ""


@pytest.mark.parametrize("failure, error", [
    ("no key", "OPENROUTER_API_KEY"), ("HTTP", "HTTP 401"), ("network", "ConnectError"),
    ("non-JSON", "unambiguous JSON"), ("bad answer", "noul must be between"),
])
def test_failures_keep_diagnostics_but_no_decision_or_credentials(
    invocation, mock_openrouter, api_body, capsys, failure, error,
):
    args, _, output = invocation

    def handler(request):
        key = client.read_api_key()
        if failure == "HTTP":
            escaped = chr(92) + f"u{ord(key[0]):04x}" + key[1:]
            return httpx.Response(401, content=f'{{"error":{{"message":"Bearer {escaped}"}}}}'.encode())
        if failure == "network":
            raise httpx.ConnectError(request.headers["authorization"], request=request)
        if failure == "non-JSON":
            return httpx.Response(200, content=f"<p>Error {key}</p>".encode())
        return httpx.Response(200, json=api_body({"type": "noul", "noul": 1.1}))

    if failure != "no key":
        mock_openrouter(handler)
    assert main(args) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert error in captured.err
    row = read_row(output)
    assert row["status"] == "error"
    assert error in row["error_message"]
    for field in ("decision", "probability_include", "probability_exclude", "native_noul",
                  "native_choice", "native_confidence"):
        assert row[field] == ""
    response = json.loads((output / "response.json").read_bytes())
    if failure in ("no key", "network"):
        assert response is None
    if failure == "HTTP":
        assert response["error"]["message"] == "[REDACTED]"
    if failure == "non-JSON":
        assert response["body_text"] == "<p>Error [REDACTED]</p>"
    if failure != "no key":
        key = client.read_api_key()
        assert key not in captured.err
        assert all(key.encode() not in artifact.read_bytes() for artifact in output.iterdir())


def test_existing_directory_blocks_a_second_api_call(invocation, mock_openrouter, api_body, capsys):
    args, _, output = invocation
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=api_body({"type": "noul", "noul": 0.4}))

    mock_openrouter(handler)
    assert main(args) == 0
    original = {p.name: p.read_bytes() for p in output.iterdir()}
    assert main(args) == 1
    assert "output already exists" in capsys.readouterr().err
    assert len(calls) == 1
    assert {p.name: p.read_bytes() for p in output.iterdir()} == original


def test_key_copied_into_article_is_rejected_before_persistence(invocation, mock_openrouter, capsys):
    args, _, output = invocation
    mock_openrouter(lambda request: pytest.fail("Credential would be sent in article text"))
    key = client.read_api_key()
    with pytest.raises(SystemExit) as exc:
        main([*args, "--title", f"An article containing {key}"])
    assert exc.value.code == 2
    assert key not in capsys.readouterr().err
    assert not output.exists()


KEV_RUN = "jaredpalmer/kev-4b@" + "d" * 40


@pytest.mark.parametrize("extra, error", [
    (["--kev"], "--kev requires --model"),
    (["--kev", "--model", "typesafe/jev-1.14"], "--kev requires a pinned Kev run"),
    (["--model", KEV_RUN], "Kev runs require --kev"),
    (["--kev", "--mock", "--model", KEV_RUN], "not allowed with argument"),
])
def test_kev_screening_requires_an_explicit_pinned_run(invocation, capsys, extra, error):
    args, _, output = invocation
    with pytest.raises(SystemExit) as exc:
        main([*args, *extra])
    assert exc.value.code == 2
    assert error in capsys.readouterr().err
    assert not output.exists()


def test_kev_screening_records_the_verified_local_run(invocation, mock_openrouter, monkeypatch, capsys):
    args, _, output = invocation
    monkeypatch.setenv("KEV_API_KEY", "job-local-kev-key")
    calls = []

    def handler(request):
        calls.append(request.url.path)
        assert request.headers["authorization"] == "Bearer job-local-kev-key"
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"models": [{"name": "kev-latest", "run": KEV_RUN}]})
        payload = json.loads(request.content)
        assert payload["model"] == KEV_RUN and payload["state"]["title"] == "Épreuve"
        return httpx.Response(200, headers={"x-typesafe-request-id": "kev-req-1"}, json={
            "model": KEV_RUN, "answers": {"screening": {"type": "noul", "noul": 0.8123}},
            "usage": {"input_tokens": 90, "output_tokens": 0}, "latency_ms": 12.5})

    mock_openrouter(handler)
    assert main([*args, "--kev", "--model", KEV_RUN]) == 0
    assert calls == ["/v1/models", "/v1/systemone"]
    row = read_row(output)
    assert (row["backend"], row["model_requested"], row["model_returned"]) == ("kev", KEV_RUN, KEV_RUN)
    assert (row["response_id"], row["provider"], row["cost_usd"]) == ("kev-req-1", "", "")
    assert row["native_noul"] == "0.8123" and row["decision"] == "INCLUDE"
    assert "[Kev] SYN-001: INCLUDE" in capsys.readouterr().out
    for artifact in output.iterdir():
        assert b"job-local-kev-key" not in artifact.read_bytes()


def test_kev_screening_stops_before_persistence_when_the_server_loaded_another_run(
        invocation, mock_openrouter, capsys):
    args, _, output = invocation
    mock_openrouter(lambda request: httpx.Response(200, json={"models": [
        {"name": "kev-latest", "run": "jaredpalmer/kev-27b@" + "e" * 40}]}))
    assert main([*args, "--kev", "--model", KEV_RUN]) == 1
    assert "not the requested" in capsys.readouterr().err
    assert not output.exists()
