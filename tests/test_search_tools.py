"""Tests for Serper search helper logic."""

from __future__ import annotations

import httpx
import pytest

import tools.search_tools as search_tools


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


@pytest.fixture(autouse=True)
def _reset_resilience_state() -> None:
    search_tools.reset_serper_resilience_state()


def test_build_german_supplier_query_contains_german_constraints() -> None:
    query = search_tools.build_german_supplier_query(
        material="Green Steel",
        region="Baden-Wuerttemberg",
    )
    assert "Hersteller" in query
    assert "Green Steel" in query
    assert "Baden-Wuerttemberg" in query


def test_search_returns_warning_when_api_key_missing(monkeypatch) -> None:
    monkeypatch.delenv("SERPER_API_KEY", raising=False)

    response = search_tools.search_german_companies(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        api_key=None,
    )

    assert response.suppliers == []
    assert response.warnings


def test_search_parses_serper_results(monkeypatch) -> None:
    payload = {
        "organic": [
            {
                "title": "EcoSteel GmbH",
                "link": "https://ecosteel.de",
                "snippet":
                "Nachhaltigkeit and ISO 14001 certified operations.",
            },
            {
                "title": "Annual report",
                "link": "https://ecosteel.de/files/Report.PDF?v=2",
                "snippet": "ISO 14001",
            },
            {
                "title": "Invalid Result",
                "link": "not-a-url",
                "snippet": "Aggregator listing",
            },
        ]
    }
    fake_response = _FakeResponse(payload=payload)

    monkeypatch.setattr(
        search_tools.httpx,
        "Client",
        lambda timeout: _FakeClient(response=fake_response),
    )

    response = search_tools.search_german_companies(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        api_key="test-key",
    )

    assert len(response.suppliers) == 1
    supplier = response.suppliers[0]
    assert supplier.name == "EcoSteel GmbH"
    assert str(supplier.website) == "https://ecosteel.de/"
    assert supplier.sustainability_hint is True


def test_search_handles_serper_http_error(monkeypatch) -> None:
    request = httpx.Request("POST", "https://google.serper.dev/search")
    response = httpx.Response(500, request=request)
    error = httpx.HTTPStatusError("server error",
                                  request=request,
                                  response=response)

    monkeypatch.setattr(
        search_tools.httpx,
        "Client",
        lambda timeout: _FakeClient(error=error),
    )

    result = search_tools.search_german_companies(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        api_key="test-key",
    )

    assert result.suppliers == []
    assert result.warnings
    assert "failed" in result.warnings[0].lower()


def test_search_returns_circuit_open_warning(monkeypatch) -> None:
    request = httpx.Request("POST", "https://google.serper.dev/search")
    response = httpx.Response(503, request=request)
    error = httpx.HTTPStatusError("service unavailable",
                                  request=request,
                                  response=response)

    monkeypatch.setattr(
        search_tools.httpx,
        "Client",
        lambda timeout: _FakeClient(error=error),
    )

    first_result = search_tools.search_german_companies(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        api_key="test-key",
        max_retries=0,
        failure_threshold=1,
        recovery_seconds=120,
    )
    assert first_result.warnings
    assert "failed" in first_result.warnings[0].lower()

    second_result = search_tools.search_german_companies(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        api_key="test-key",
        max_retries=0,
        failure_threshold=1,
        recovery_seconds=120,
    )

    assert second_result.suppliers == []
    assert second_result.warnings
    assert "circuit breaker" in second_result.warnings[0].lower()


def test_search_truncates_snippets(monkeypatch) -> None:
    payload = {
        "organic": [{
            "title": "EcoSteel GmbH",
            "link": "https://ecosteel.de",
            "snippet": "A" * 400,
        }]
    }
    fake_response = _FakeResponse(payload=payload)

    monkeypatch.setattr(
        search_tools.httpx,
        "Client",
        lambda timeout: _FakeClient(response=fake_response),
    )

    response = search_tools.search_german_companies(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        api_key="test-key",
        snippet_max_chars=120,
    )

    assert len(response.suppliers) == 1
    assert len(response.suppliers[0].snippet) <= 120
