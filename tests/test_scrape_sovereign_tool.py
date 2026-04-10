"""Tests for Firecrawl scraping tool behavior."""

from __future__ import annotations

import httpx

import tools.scrape_sovereign_tool as scrape_tools


class _FakeResponse:

    def __init__(self, payload: dict, error: Exception | None = None) -> None:
        self._payload = payload
        self._error = error

    def raise_for_status(self) -> None:
        if self._error is not None:
            raise self._error

    def json(self) -> dict:
        return self._payload


class _FakeClient:

    def __init__(self,
                 response: _FakeResponse | None = None,
                 error: Exception | None = None) -> None:
        self._response = response
        self._error = error

    def __enter__(self) -> _FakeClient:
        return self

    def __exit__(self, exc_type, exc,
                 tb) -> None:  # type: ignore[no-untyped-def]
        return None

    def post(self, *_args,
             **_kwargs) -> _FakeResponse:  # type: ignore[no-untyped-def]
        if self._error is not None:
            raise self._error
        assert self._response is not None
        return self._response


def test_scrape_returns_warning_when_api_key_missing() -> None:
    tool = scrape_tools.ScrapeSovereignTool(api_key=None)
    result = tool.scrape("https://supplier.de")

    assert result.has_sustainability_data is False
    assert result.warnings
    assert result.warnings[0].code == "missing_api_key"


def test_scrape_detects_sustainability_data(monkeypatch) -> None:
    payload = {
        "data": {
            "markdown":
            "Unsere Nachhaltigkeit ist zentral. ISO 14001 ist zertifiziert.",
        }
    }
    fake_response = _FakeResponse(payload=payload)

    monkeypatch.setattr(
        scrape_tools.httpx,
        "Client",
        lambda timeout: _FakeClient(response=fake_response),
    )

    tool = scrape_tools.ScrapeSovereignTool(api_key="test-key")
    result = tool.scrape("https://supplier.de")

    assert result.has_sustainability_data is True
    assert result.evidence_snippets
    assert result.warnings == []


def test_scrape_warns_when_sustainability_data_missing(monkeypatch) -> None:
    payload = {
        "data": {
            "markdown":
            "Willkommen auf unserer Unternehmensseite mit Produktneuigkeiten.",
        }
    }
    fake_response = _FakeResponse(payload=payload)

    monkeypatch.setattr(
        scrape_tools.httpx,
        "Client",
        lambda timeout: _FakeClient(response=fake_response),
    )

    tool = scrape_tools.ScrapeSovereignTool(api_key="test-key")
    result = tool.scrape("https://supplier.de")

    assert result.has_sustainability_data is False
    assert result.warnings
    assert result.warnings[0].code == "missing_sustainability_data"


def test_scrape_handles_request_failure(monkeypatch) -> None:
    request = httpx.Request("POST", "https://api.firecrawl.dev/v1/scrape")
    error = httpx.ConnectError("connection failed", request=request)

    monkeypatch.setattr(
        scrape_tools.httpx,
        "Client",
        lambda timeout: _FakeClient(error=error),
    )

    tool = scrape_tools.ScrapeSovereignTool(api_key="test-key")
    result = tool.scrape("https://supplier.de")

    assert result.has_sustainability_data is False
    assert result.warnings
    assert result.warnings[0].code == "request_failed"


def test_scrape_returns_circuit_open_after_threshold(monkeypatch) -> None:
    request = httpx.Request("POST", "https://api.firecrawl.dev/v1/scrape")
    error = httpx.ConnectError("connection failed", request=request)

    monkeypatch.setattr(
        scrape_tools.httpx,
        "Client",
        lambda timeout: _FakeClient(error=error),
    )

    tool = scrape_tools.ScrapeSovereignTool(
        api_key="test-key",
        max_retries=0,
        failure_threshold=1,
        recovery_seconds=120,
    )

    first_result = tool.scrape("https://supplier.de")
    assert first_result.warnings
    assert first_result.warnings[0].code == "request_failed"

    second_result = tool.scrape("https://supplier.de")
    assert second_result.warnings
    assert second_result.warnings[0].code == "circuit_open"


def test_scrape_truncates_markdown(monkeypatch) -> None:
    payload = {
        "data": {
            "markdown": "Nachhaltigkeit " + ("A" * 1000),
        }
    }
    fake_response = _FakeResponse(payload=payload)

    monkeypatch.setattr(
        scrape_tools.httpx,
        "Client",
        lambda timeout: _FakeClient(response=fake_response),
    )

    tool = scrape_tools.ScrapeSovereignTool(
        api_key="test-key",
        markdown_max_chars=300,
    )
    result = tool.scrape("https://supplier.de")

    assert len(result.markdown) <= 300
