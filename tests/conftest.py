"""Shared test setup."""

import httpx
import pytest


@pytest.fixture(autouse=True)
def _no_real_services(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide local API keys and block real HTTP requests."""
    monkeypatch.setenv("SERPER_API_KEY", "")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "")

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Tests must not send real HTTP requests")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)
