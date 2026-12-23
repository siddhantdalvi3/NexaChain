"""Serper search utilities for discovering German suppliers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, HttpUrl, ValidationError

SERPER_SEARCH_ENDPOINT = "https://google.serper.dev/search"
DOCUMENT_SUFFIXES = (".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx")


def _read_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    try:
        return int(raw_value)
    except ValueError:
        return default


def _truncate_text(value: str, max_chars: int) -> str:
    """Return bounded text to keep tool payloads compact."""
    if max_chars <= 0:
        return ""
    if len(value) <= max_chars:
        return value
    if max_chars <= 3:
        return value[:max_chars]
    return f"{value[:max_chars - 3]}..."


def _strip_control_chars(value: str) -> str:
    return "".join(ch for ch in value if ch.isprintable() or ch in "\n\t")


@dataclass
class _CircuitState:
    failure_count: int = 0
    open_until: datetime | None = None

    def is_open(self) -> bool:
        if self.open_until is None:
            return False
        return datetime.now(UTC) < self.open_until

    def register_success(self) -> None:
        self.failure_count = 0
        self.open_until = None

    def register_failure(self, *, threshold: int,
                         recovery_seconds: int) -> None:
        self.failure_count += 1
        if self.failure_count >= threshold:
            self.open_until = datetime.now(UTC) + timedelta(
                seconds=recovery_seconds)


_SERPER_CIRCUIT_STATE = _CircuitState()


def reset_serper_resilience_state() -> None:
    """Reset Serper circuit state. Primarily for tests."""
    _SERPER_CIRCUIT_STATE.register_success()


class SupplierCandidate(BaseModel):
    """Normalized supplier candidate from Serper search results."""

    name: str
    website: HttpUrl
    snippet: str = ""
    sustainability_hint: bool = False
    source_rank: int = Field(ge=1)


class SupplierSearchResponse(BaseModel):
    """Structured search response with warnings."""

    query: str
    material: str
    region: str
    suppliers: list[SupplierCandidate] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def build_german_supplier_query(material: str, region: str) -> str:
    """Build a German supplier-focused search query."""
    normalized_material = material.strip()
    normalized_region = region.strip()

    if not normalized_material:
        raise ValueError("material must not be empty")
    if not normalized_region:
        raise ValueError("region must not be empty")

    return f"{normalized_material} Hersteller Lieferant {normalized_region} GmbH -filetype:pdf"


def _is_document_link(link: str) -> bool:
    return urlsplit(link).path.lower().endswith(DOCUMENT_SUFFIXES)


def search_german_companies(
    material: str,
    region: str,
    *,
    limit: int = 5,
    api_key: str | None = None,
    timeout_seconds: float = 30.0,
    max_retries: int | None = None,
    failure_threshold: int | None = None,
    recovery_seconds: int | None = None,
    snippet_max_chars: int | None = None,
    query: str | None = None,
) -> SupplierSearchResponse:
    """Search for German companies relevant to a material and region.

    `query` replaces the default query, for example to search one supplier's website.
    Returns a normalized response with warnings instead of raising on common runtime errors.
    """
    query = query or build_german_supplier_query(material=material, region=region)
    warnings: list[str] = []
    supplier_limit = min(max(limit, 1), 10)
    resolved_max_retries = (max_retries if max_retries is not None else
                            _read_int_env("TOOL_MAX_RETRIES", 2))
    resolved_failure_threshold = (failure_threshold if failure_threshold
                                  is not None else _read_int_env(
                                      "CIRCUIT_BREAKER_FAILURE_THRESHOLD", 3))
    resolved_recovery_seconds = (recovery_seconds if recovery_seconds
                                 is not None else _read_int_env(
                                     "CIRCUIT_BREAKER_RECOVERY_SECONDS", 60))
    resolved_snippet_max_chars = (snippet_max_chars if snippet_max_chars
                                  is not None else _read_int_env(
                                      "SEARCH_SNIPPET_MAX_CHARS", 220))

    resolved_api_key = api_key or os.getenv("SERPER_API_KEY")
    if not resolved_api_key:
        return SupplierSearchResponse(
            query=query,
            material=material,
            region=region,
            warnings=[
                "SERPER_API_KEY is missing. Returning empty supplier list."
            ],
        )

    payload: dict[str, Any] = {
        "q": query,
        "gl": "de",
        "hl": "de",
        "num": supplier_limit,
    }
    headers = {
        "X-API-KEY": resolved_api_key,
        "Content-Type": "application/json",
    }

    if _SERPER_CIRCUIT_STATE.is_open():
        warnings.append(
            "Serper circuit breaker is open. Temporary request block is active."
        )
        return SupplierSearchResponse(
            query=query,
            material=material,
            region=region,
            warnings=warnings,
        )

    total_attempts = max(resolved_max_retries, 0) + 1
    response: httpx.Response | None = None
    last_error: Exception | None = None

    for attempt in range(1, total_attempts + 1):
        try:
            with httpx.Client(timeout=timeout_seconds) as client:
                response = client.post(
                    SERPER_SEARCH_ENDPOINT,
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
            _SERPER_CIRCUIT_STATE.register_success()
            break
        except (httpx.TimeoutException, httpx.HTTPError) as exc:
            last_error = exc
            if attempt < total_attempts:
                continue

            _SERPER_CIRCUIT_STATE.register_failure(
                threshold=max(resolved_failure_threshold, 1),
                recovery_seconds=max(resolved_recovery_seconds, 10),
            )
            warnings.append(
                "Serper request failed after "
                f"{total_attempts} attempt(s): {type(exc).__name__}.")
            if _SERPER_CIRCUIT_STATE.is_open():
                warnings.append(
                    "Serper circuit breaker opened after repeated failures.")
            return SupplierSearchResponse(
                query=query,
                material=material,
                region=region,
                warnings=warnings,
            )

    if response is None:
        warnings.append("Serper request did not return a response payload.")
        if last_error is not None:
            warnings.append(f"Last Serper error: {type(last_error).__name__}")
        return SupplierSearchResponse(
            query=query,
            material=material,
            region=region,
            warnings=warnings,
        )

    result_json = response.json()
    organic = result_json.get("organic", [])
    suppliers: list[SupplierCandidate] = []

    for rank, row in enumerate(organic, start=1):
        if len(suppliers) >= supplier_limit:
            break

        title = " ".join(str(row.get("title", "")).split())
        link = str(row.get("link", "")).strip()
        if _is_document_link(link):
            continue
        snippet = " ".join(str(row.get("snippet", "")).split())
        snippet = _strip_control_chars(snippet)
        snippet = _truncate_text(snippet, max(resolved_snippet_max_chars, 40))
        combined_text = f"{title} {snippet}".lower()
        sustainability_hint = any(keyword in combined_text for keyword in (
            "sustainability",
            "nachhaltigkeit",
            "esg",
            "iso 14001",
            "iso 45001",
            "menschenrechte",
            "human rights",
        ))

        try:
            suppliers.append(
                SupplierCandidate(
                    name=title or "Unknown Supplier",
                    website=HttpUrl(link),
                    snippet=snippet,
                    sustainability_hint=sustainability_hint,
                    source_rank=rank,
                ))
        except ValidationError:
            continue

    if not suppliers:
        warnings.append(
            "No valid supplier websites were extracted from Serper response.")

    return SupplierSearchResponse(
        query=query,
        material=material,
        region=region,
        suppliers=suppliers,
        warnings=warnings,
    )
