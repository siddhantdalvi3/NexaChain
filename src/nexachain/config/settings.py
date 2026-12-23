"""Application settings for NexaChain AI."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Typed environment configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "production"] = "development"
    default_model: str = "mistral:latest"
    ollama_base_url: AnyHttpUrl | str = "http://localhost:11434"

    serper_api_key: str | None = None
    firecrawl_api_key: str | None = None

    max_iterations: int = Field(default=5, ge=1, le=10)
    request_timeout_seconds: float = Field(default=30.0, ge=5.0, le=120.0)
    agent_max_retry_limit: int = Field(default=0, ge=0, le=5)
    agent_max_execution_time_seconds: int = Field(default=600, ge=30, le=3600)

    llm_preflight_enabled: bool = True
    llm_preflight_timeout_seconds: float = Field(default=60.0, ge=1.0, le=300.0)
    llm_sanitize_error_labels: bool = True
    llm_runner_failure_threshold: int = Field(default=1, ge=1, le=10)
    llm_runner_recovery_seconds: int = Field(default=120, ge=10, le=3600)

    tool_max_retries: int = Field(default=2, ge=0, le=5)
    circuit_breaker_failure_threshold: int = Field(default=3, ge=1, le=10)
    circuit_breaker_recovery_seconds: int = Field(default=60, ge=10, le=3600)
    search_snippet_max_chars: int = Field(default=220, ge=80, le=1000)
    scrape_markdown_max_chars: int = Field(default=50000, ge=200, le=50000)
    scrape_evidence_snippet_max_chars: int = Field(default=280, ge=80, le=1000)

    cache_ttl_seconds: int = Field(default=900, ge=0, le=86400)
    cache_max_entries: int = Field(default=128, ge=1, le=1000)

    persist_telemetry: bool = True
    telemetry_log_path: str = "output/telemetry.jsonl"

    persist_review_audit: bool = True
    review_audit_log_path: str = "output/review_audit.jsonl"

    @property
    def show_raw_thoughts(self) -> bool:
        """Return True when raw traces are allowed."""
        return self.app_env == "development"


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached settings instance."""
    return AppSettings()
