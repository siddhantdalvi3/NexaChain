"""Firecrawl scraping utility with sustainability-data guardrails."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

FIRECRAWL_SCRAPE_ENDPOINT = "https://api.firecrawl.dev/v2/scrape"

SUSTAINABILITY_KEYWORDS = (
    "nachhaltigkeit",
    "sustainability",
    "esg",
    "co2",
    "carbon",
    "emission",
    "menschenrechte",
    "human rights",
    "iso 14001",
    "iso 45001",
    "lieferkette",
)


def _read_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    try:
        return int(raw_value)
    except ValueError:
        return default


def _truncate_text(value: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(value) <= max_chars:
        return value
    if max_chars <= 3:
        return value[:max_chars]
    return f"{value[:max_chars - 3]}..."


def _strip_control_chars(value: str) -> str:
    """Remove non-printable control characters that can destabilize prompts."""
    return "".join(ch for ch in value if ch.isprintable() or ch in "\n\t")


def _is_permanent_error(exc: Exception) -> bool:
    """Return True for client errors that a retry cannot fix. 429 (rate limit) can be retried."""
    if not isinstance(exc, httpx.HTTPStatusError):
        return False
    status = exc.response.status_code
    return 400 <= status < 500 and status != 429


def _describe_error(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


class ScrapeWarning(BaseModel):
    """Structured warning output for scraping outcomes."""

    code: Literal[
        "missing_api_key",
        "circuit_open",
        "request_failed",
        "invalid_response",
        "empty_markdown",
        "missing_sustainability_data",
    ]
    message: str


class ScrapeSovereignResult(BaseModel):
    """Structured result from Firecrawl scraping."""

    url: str
    scraped_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    markdown: str = ""
    evidence_snippets: list[str] = Field(default_factory=list)
    has_sustainability_data: bool = False
    warnings: list[ScrapeWarning] = Field(default_factory=list)


class ScrapeSovereignTool:
    """Tool wrapper around Firecrawl scrape endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: float = 35.0,
        max_retries: int | None = None,
        failure_threshold: int | None = None,
        recovery_seconds: int | None = None,
        markdown_max_chars: int | None = None,
        evidence_snippet_max_chars: int | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("FIRECRAWL_API_KEY")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(
            max_retries if max_retries is not None else int(
                os.getenv("TOOL_MAX_RETRIES", "1")),
            0,
        )
        self.failure_threshold = max(
            failure_threshold if failure_threshold is not None else int(
                os.getenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "3")),
            1,
        )
        self.recovery_seconds = max(
            recovery_seconds if recovery_seconds is not None else int(
                os.getenv("CIRCUIT_BREAKER_RECOVERY_SECONDS", "60")),
            10,
        )
        self.markdown_max_chars = max(
            markdown_max_chars if markdown_max_chars is not None else
            _read_int_env("SCRAPE_MARKDOWN_MAX_CHARS", 2500),
            200,
        )
        self.evidence_snippet_max_chars = max(
            evidence_snippet_max_chars
            if evidence_snippet_max_chars is not None else _read_int_env(
                "SCRAPE_EVIDENCE_SNIPPET_MAX_CHARS", 280),
            80,
        )
        self._failure_count = 0
        self._circuit_open_until: datetime | None = None

    def scrape(self, url: str) -> ScrapeSovereignResult:
        """Scrape a supplier site and detect sustainability evidence."""
        if not self.api_key:
            return self._empty_with_warning(
                url=url,
                code="missing_api_key",
                message=
                "FIRECRAWL_API_KEY is missing. Cannot scrape supplier website.",
            )

        if self._is_circuit_open():
            return self._empty_with_warning(
                url=url,
                code="circuit_open",
                message=
                "Firecrawl circuit breaker is open due to recent failures.",
            )

        payload: dict[str, Any] = {
            "url": url,
            "formats": ["markdown"],
            "onlyMainContent": True,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        total_attempts = self.max_retries + 1
        body: dict[str, Any] | None = None
        last_error: Exception | None = None

        for attempt in range(1, total_attempts + 1):
            try:
                with httpx.Client(timeout=self.timeout_seconds) as client:
                    response = client.post(
                        FIRECRAWL_SCRAPE_ENDPOINT,
                        headers=headers,
                        json=payload,
                    )
                    response.raise_for_status()
                    raw_body = response.json()

                if not isinstance(raw_body, dict):
                    raise ValueError(
                        "Firecrawl response was not a JSON object.")

                body = raw_body
                self._register_success()
                break
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                if attempt < total_attempts and not _is_permanent_error(exc):
                    continue

                self._register_failure()
                warning_code: Literal[
                    "missing_api_key",
                    "circuit_open",
                    "request_failed",
                    "invalid_response",
                    "empty_markdown",
                    "missing_sustainability_data",
                ]
                warning_code = ("invalid_response" if isinstance(
                    exc, ValueError) else "request_failed")
                message = (
                    f"Firecrawl request failed after {attempt} attempt(s): "
                    f"{_describe_error(exc)}.")
                if self._is_circuit_open():
                    message = f"{message} Circuit breaker opened."

                return self._empty_with_warning(
                    url=url,
                    code=warning_code,
                    message=message,
                )

        if body is None:
            error_name = type(
                last_error).__name__ if last_error else "UnknownError"
            return self._empty_with_warning(
                url=url,
                code="request_failed",
                message=
                f"Firecrawl request produced no response body ({error_name}).",
            )

        markdown = self._extract_markdown(body)
        markdown = _strip_control_chars(markdown)
        if not markdown.strip():
            return self._empty_with_warning(
                url=url,
                code="empty_markdown",
                message="Supplier website returned no markdown content.",
            )

        # Search the whole page before shortening it for the prompt.
        snippets = self._extract_sustainability_snippets(markdown)
        markdown = _truncate_text(markdown, self.markdown_max_chars)
        warnings: list[ScrapeWarning] = []

        if not snippets:
            warnings.append(
                ScrapeWarning(
                    code="missing_sustainability_data",
                    message=(
                        "No sustainability data detected on supplier site. "
                        "Audit should return Warning for unsupported criteria."
                    ),
                ))

        return ScrapeSovereignResult(
            url=url,
            markdown=markdown,
            evidence_snippets=snippets,
            has_sustainability_data=bool(snippets),
            warnings=warnings,
        )

    def _is_circuit_open(self) -> bool:
        if self._circuit_open_until is None:
            return False
        return datetime.now(UTC) < self._circuit_open_until

    def _register_success(self) -> None:
        self._failure_count = 0
        self._circuit_open_until = None

    def _register_failure(self) -> None:
        self._failure_count += 1
        if self._failure_count >= self.failure_threshold:
            self._circuit_open_until = datetime.now(UTC) + timedelta(
                seconds=self.recovery_seconds)

    def _extract_markdown(self, body: dict[str, Any]) -> str:
        data = body.get("data")
        if isinstance(data, dict):
            markdown = data.get("markdown")
            if isinstance(markdown, str):
                return markdown

        markdown = body.get("markdown")
        if isinstance(markdown, str):
            return markdown

        return ""

    def _extract_sustainability_snippets(self, markdown: str) -> list[str]:
        snippets: list[str] = []

        for line in markdown.splitlines():
            normalized = " ".join(line.split())
            normalized = _strip_control_chars(normalized)
            if not normalized:
                continue

            lowered = normalized.lower()
            if any(keyword in lowered for keyword in SUSTAINABILITY_KEYWORDS):
                snippets.append(
                    _truncate_text(normalized,
                                   self.evidence_snippet_max_chars))

            if len(snippets) >= 8:
                break

        return snippets

    def _empty_with_warning(
        self,
        *,
        url: str,
        code: Literal[
            "missing_api_key",
            "circuit_open",
            "request_failed",
            "invalid_response",
            "empty_markdown",
            "missing_sustainability_data",
        ],
        message: str,
    ) -> ScrapeSovereignResult:
        return ScrapeSovereignResult(
            url=url,
            warnings=[ScrapeWarning(code=code, message=message)],
        )
