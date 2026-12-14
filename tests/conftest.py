import sqlite3
from contextlib import closing
from shutil import copyfile

import httpx
import pytest

EXAMPLE_KEY = "test-key-for-mocked-openrouter"
HTTP_CLIENT = httpx.Client


@pytest.fixture(autouse=True)
def mock_openrouter(monkeypatch):
    """Give tests a mock transport and reject every unexpected HTTP attempt."""
    for variable in ("OPENROUTER_API_KEY", "KEV_API_KEY", "KEV_BASE_URL"):
        monkeypatch.delenv(variable, raising=False)

    def unexpected(request):
        pytest.fail(f"Unexpected HTTP call to {request.url}")

    handler = unexpected

    def client(**options):
        transport = options.get("transport")
        if transport is None:
            options["transport"] = httpx.MockTransport(handler)
        elif not isinstance(transport, httpx.MockTransport):
            pytest.fail("Tests must use MockJev or an HTTPX mock transport.")
        return HTTP_CLIENT(**options)

    def install(replacement):
        nonlocal handler
        handler = replacement
        monkeypatch.setenv("OPENROUTER_API_KEY", EXAMPLE_KEY)

    monkeypatch.setattr(httpx, "Client", client)
    return install


@pytest.fixture
def api_body():
    """Build response fixtures using the OpenRouter Decisions wire fields."""
    def make(answer):
        return {
            "model": "typesafe/jev-1.14-20261014",
            "answers": {"screening": answer},
            "usage": {"input_tokens": 475, "output_tokens": 0, "cost": 0.00001995},
            "id": "gen-dec-mocked",
            "provider": "TypeSafe",
        }

    return make


@pytest.fixture(scope="session")
def research_schema(tmp_path_factory):
    path = tmp_path_factory.mktemp("schema") / "research.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE Dataset (DatasetID TEXT PRIMARY KEY, Name TEXT);
            CREATE TABLE Articles (Key TEXT PRIMARY KEY, DatasetID TEXT, Title TEXT, Abstract TEXT,
                                   ScreenedDecision TEXT, FinalDecision TEXT);
        """)
    return path


@pytest.fixture
def research_database(tmp_path, research_schema):
    path = tmp_path / research_schema.name
    copyfile(research_schema, path)
    return path
