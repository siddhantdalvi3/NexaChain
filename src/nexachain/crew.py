"""Crew assembly and execution for NexaChain AI."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any, TypeVar
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import yaml
from crewai import Agent, Crew, Process, Task
from pydantic import BaseModel, ValidationError

from nexachain.config.settings import AppSettings, get_settings
from nexachain.persistence import append_jsonl_record
from nexachain.reporting import (
    Page,
    check_audit,
    collect_evidence,
    describe_findings,
    find_german_address,
    format_evidence,
    overall_status,
    strip_code_fence,
    summarize,
    verified_share,
)
from nexachain.schemas.compliance import (
    ComplianceCriterion,
    ComplianceReport,
    SupplierComplianceReport,
)
from nexachain.schemas.draft import Recommendation, Shortlist, SupplierAudit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.scrape_sovereign_tool import ScrapeSovereignTool  # noqa: E402
from tools.search_tools import SupplierSearchResponse, search_german_companies  # noqa: E402

# What to look for on each supplier's own website.
TOPIC_QUERIES = {
    "human_rights": 'Menschenrechte OR "human rights" OR Verhaltenskodex OR LkSG',
    "iso": 'Zertifikate "ISO 9001" OR "ISO 14001" OR "ISO 45001" OR "ISO 50001"',
    "imprint": "Impressum",
}

AuditEventHandler = Callable[[str, str, str], None]
FormT = TypeVar("FormT", bound=BaseModel)


@dataclass
class _CacheEntry:
    created_at: datetime
    report: ComplianceReport


@dataclass
class _TelemetryState:
    total_runs: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    fallback_runs: int = 0
    durations_ms: list[float] = field(default_factory=list)


@dataclass
class _LlmRunnerState:
    consecutive_failures: int = 0
    circuit_open_until: datetime | None = None


_RUN_CACHE: dict[tuple[str, str], _CacheEntry] = {}
_TELEMETRY_STATE = _TelemetryState()
_LLM_RUNNER_STATE = _LlmRunnerState()


def _cache_key(material: str, region: str) -> tuple[str, str]:
    return (material.strip().lower(), region.strip().lower())


def _evict_expired_cache(ttl_seconds: int) -> None:
    if ttl_seconds <= 0:
        _RUN_CACHE.clear()
        return

    now = datetime.now(UTC)
    expiry = timedelta(seconds=ttl_seconds)
    expired_keys = [
        key for key, entry in _RUN_CACHE.items()
        if now - entry.created_at > expiry
    ]
    for key in expired_keys:
        _RUN_CACHE.pop(key, None)


def _cache_get(key: tuple[str, str]) -> ComplianceReport | None:
    entry = _RUN_CACHE.get(key)
    return entry.report.model_copy(deep=True) if entry else None


def _cache_put(*, key: tuple[str, str], report: ComplianceReport, max_entries: int) -> None:
    _RUN_CACHE[key] = _CacheEntry(
        created_at=datetime.now(UTC), report=report.model_copy(deep=True)
    )
    if len(_RUN_CACHE) > max_entries:
        oldest_key = min(_RUN_CACHE, key=lambda item_key: _RUN_CACHE[item_key].created_at)
        _RUN_CACHE.pop(oldest_key, None)


def _record_telemetry(*, duration_ms: float, cache_hit: bool,
                      fallback: bool) -> None:
    _TELEMETRY_STATE.total_runs += 1
    if cache_hit:
        _TELEMETRY_STATE.cache_hits += 1
    else:
        _TELEMETRY_STATE.cache_misses += 1

    if fallback:
        _TELEMETRY_STATE.fallback_runs += 1

    _TELEMETRY_STATE.durations_ms.append(duration_ms)
    if len(_TELEMETRY_STATE.durations_ms) > 200:
        _TELEMETRY_STATE.durations_ms.pop(0)


def _persist_telemetry_event(
    *,
    settings: AppSettings,
    run_id: str,
    material: str,
    region: str,
    duration_ms: float,
    cache_hit: bool,
    fallback: bool,
    source: str,
    event_handler: AuditEventHandler | None,
) -> None:
    if not settings.persist_telemetry:
        return

    payload = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "material": material,
        "region": region,
        "duration_ms": round(duration_ms, 2),
        "cache_hit": cache_hit,
        "fallback": fallback,
        "source": source,
        "telemetry": get_telemetry_snapshot(),
    }

    try:
        resolved_path = append_jsonl_record(settings.telemetry_log_path,
                                            payload)
    except OSError as exc:
        _emit_event(
            event_handler,
            "telemetry",
            f"Failed to persist telemetry: {exc}",
            "warning",
        )
        return

    _emit_event(
        event_handler,
        "telemetry",
        f"Telemetry persisted to {resolved_path}",
    )


def get_telemetry_snapshot() -> dict[str, Any]:
    """Return runtime telemetry snapshot for UI reporting."""
    durations = _TELEMETRY_STATE.durations_ms
    average_ms = (sum(durations) / len(durations)) if durations else 0.0
    hit_rate = (_TELEMETRY_STATE.cache_hits / _TELEMETRY_STATE.total_runs
                if _TELEMETRY_STATE.total_runs else 0.0)

    return {
        "total_runs": _TELEMETRY_STATE.total_runs,
        "cache_hits": _TELEMETRY_STATE.cache_hits,
        "cache_misses": _TELEMETRY_STATE.cache_misses,
        "cache_hit_rate": round(hit_rate, 4),
        "fallback_runs": _TELEMETRY_STATE.fallback_runs,
        "average_duration_ms": round(average_ms, 2),
        "last_duration_ms": round(durations[-1], 2) if durations else 0.0,
        "cache_size": len(_RUN_CACHE),
    }


def reset_runtime_state() -> None:
    """Reset runtime cache and telemetry. Intended for tests."""
    _RUN_CACHE.clear()
    _TELEMETRY_STATE.total_runs = 0
    _TELEMETRY_STATE.cache_hits = 0
    _TELEMETRY_STATE.cache_misses = 0
    _TELEMETRY_STATE.fallback_runs = 0
    _TELEMETRY_STATE.durations_ms.clear()
    _LLM_RUNNER_STATE.consecutive_failures = 0
    _LLM_RUNNER_STATE.circuit_open_until = None


def _sanitize_llm_error_text(message: str) -> str:
    """Normalize provider-compatibility labels in runtime error text."""
    return message.replace(
        "OpenAI API call failed",
        "Local LLM API call failed (OpenAI-compatible transport)",
    )


def _is_model_runner_stopped_error(message: str) -> bool:
    lowered = message.lower()
    return "model runner has unexpectedly stopped" in lowered


def _is_llm_runner_circuit_open() -> bool:
    open_until = _LLM_RUNNER_STATE.circuit_open_until
    if open_until is None:
        return False
    return datetime.now(UTC) < open_until


def _register_llm_runner_success() -> None:
    _LLM_RUNNER_STATE.consecutive_failures = 0
    _LLM_RUNNER_STATE.circuit_open_until = None


def _register_llm_runner_failure(*, threshold: int,
                                 recovery_seconds: int) -> None:
    _LLM_RUNNER_STATE.consecutive_failures += 1
    if _LLM_RUNNER_STATE.consecutive_failures < threshold:
        return

    _LLM_RUNNER_STATE.circuit_open_until = datetime.now(UTC) + timedelta(
        seconds=recovery_seconds)


def _emit_event(
    event_handler: AuditEventHandler | None,
    stage: str,
    message: str,
    severity: str = "info",
) -> None:
    if event_handler is None:
        return

    event_handler(stage, message, severity)


def _load_yaml_file(file_path: Path) -> dict[str, Any]:
    if not file_path.exists():
        raise FileNotFoundError(f"Missing config file: {file_path}")

    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {file_path}")

    return data


def _resolve_llm_model(default_model: str) -> str:
    """Resolve provider-qualified model string and enforce Ollama-only runtime."""
    normalized = default_model.strip()
    if not normalized:
        return "ollama/mistral:latest"

    if normalized.startswith("ollama/"):
        return normalized

    if normalized.startswith("openai/") or normalized.startswith("gpt-"):
        return "ollama/mistral:latest"

    if "/" in normalized:
        _provider, model_name = normalized.split("/", maxsplit=1)
        return f"ollama/{model_name}"

    return f"ollama/{normalized}"


def _extract_model_name(resolved_model: str) -> str:
    if "/" not in resolved_model:
        return resolved_model
    return resolved_model.split("/", maxsplit=1)[1]


def _check_ollama_model_health(
    *,
    base_url: str,
    model_name: str,
    timeout_seconds: float,
) -> tuple[bool, str]:
    """Return whether Ollama model exists and responds to a minimal probe."""
    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            tags_response = client.get(f"{base_url.rstrip('/')}/api/tags")
            tags_response.raise_for_status()
            tags_payload = tags_response.json()

            models = tags_payload.get("models", [])
            available = {
                str(item.get("name", ""))
                for item in models if isinstance(item, dict)
            }
            if model_name not in available:
                return False, f"Model '{model_name}' not found in Ollama tags."

            probe_response = client.post(
                f"{base_url.rstrip('/')}/api/generate",
                json={
                    "model": model_name,
                    "prompt": "ping",
                    "stream": False,
                    "options": {
                        "num_predict": 1
                    },
                },
            )
            probe_response.raise_for_status()
            probe_payload = probe_response.json()

            if probe_payload.get("response") is None:
                return False, "Ollama preflight returned no response token."
    except (httpx.HTTPError, ValueError) as exc:
        return False, f"Ollama preflight failed: {type(exc).__name__}: {exc}"

    return True, "ok"


def build_agents(settings: AppSettings | None = None) -> dict[str, Agent]:
    """Create agents from YAML configuration."""
    resolved_settings = settings or get_settings()
    os.environ["OLLAMA_API_BASE"] = str(resolved_settings.ollama_base_url)
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ.pop("OPENAI_BASE_URL", None)

    return {
        name: Agent(
            role=str(item["role"]),
            goal=str(item["goal"]),
            backstory=str(item["backstory"]),
            allow_delegation=False,
            verbose=resolved_settings.show_raw_thoughts,
            max_iter=resolved_settings.max_iterations,
            max_retry_limit=resolved_settings.agent_max_retry_limit,
            max_execution_time=resolved_settings.agent_max_execution_time_seconds,
            llm=_resolve_llm_model(resolved_settings.default_model),
        )
        for name, item in _load_yaml_file(CONFIG_DIR / "agents.yaml").items()
    }


class NoSuppliersError(RuntimeError):
    """The search found no usable supplier."""


class InvalidAnswerError(ValueError):
    """The model's answer did not fit the requested form."""


def ask_agent(
    agents: dict[str, Agent],
    task_name: str,
    form: type[FormT],
    inputs: dict[str, str],
    settings: AppSettings,
) -> FormT:
    """Run one task from the YAML configuration and return the filled-in form."""
    config = _load_yaml_file(CONFIG_DIR / "tasks.yaml")[task_name]
    agent = agents[config["agent"]]
    # Page text can contain braces, so it is inserted here and not by CrewAI's own templating.
    task = Task(
        description=config["description"].format(**inputs),
        expected_output=config["expected_output"],
        agent=agent,
        output_pydantic=form,
    )
    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=settings.show_raw_thoughts,
    )
    output = crew.kickoff()
    answer = getattr(output, "pydantic", None)
    if isinstance(answer, form):
        return answer
    raw = str(getattr(output, "raw", ""))
    try:
        return form.model_validate_json(strip_code_fence(raw))
    except ValidationError as exc:
        raise InvalidAnswerError(f"{task_name}: {exc.errors()[0]['msg']}") from exc


def _search(
    settings: AppSettings, material: str, region: str, limit: int, query: str | None = None
) -> SupplierSearchResponse:
    return search_german_companies(
        material=material,
        region=region,
        limit=limit,
        query=query,
        api_key=settings.serper_api_key,
        timeout_seconds=settings.request_timeout_seconds,
        max_retries=settings.tool_max_retries,
        failure_threshold=settings.circuit_breaker_failure_threshold,
        recovery_seconds=settings.circuit_breaker_recovery_seconds,
        snippet_max_chars=settings.search_snippet_max_chars,
    )


def _collect_pages(
    url: str,
    material: str,
    region: str,
    scraper: ScrapeSovereignTool,
    settings: AppSettings,
    event_handler: AuditEventHandler | None,
) -> dict[str, Page]:
    """Scrape the page found first, plus the best page per topic on the same website."""
    host = (urlsplit(url).hostname or "").removeprefix("www.")

    def find(topic: str) -> str | None:
        query = f"site:{host} {TOPIC_QUERIES[topic]}"
        results = _search(settings, material, region, limit=1, query=query).suppliers
        return str(results[0].website) if results else None

    with ThreadPoolExecutor(max_workers=len(TOPIC_QUERIES)) as pool:
        found = dict(zip(TOPIC_QUERIES, pool.map(find, TOPIC_QUERIES), strict=True))
        topics = {"start": url} | {topic: link for topic, link in found.items() if link}
        urls = list(dict.fromkeys(topics.values()))
        scraped = dict(zip(urls, pool.map(scraper.scrape, urls), strict=True))

    for link, result in scraped.items():
        if not result.markdown:
            _emit_event(
                event_handler, "audit", f"{link}: {result.warnings[0].message}", "warning"
            )
    return {topic: Page(link, scraped[link].markdown) for topic, link in topics.items()}


def _shortlist(
    agents: dict[str, Agent], material: str, region: str, settings: AppSettings
) -> list[tuple[str, str]]:
    """Search for suppliers and let the sourcing agent pick from the results."""
    response = _search(settings, material, region, limit=8)
    results = response.suppliers
    if not results:
        raise NoSuppliersError("; ".join(response.warnings) or "The search returned no results.")

    listing = "\n".join(
        f"{number}. {item.name} | {item.website} | {item.snippet}"
        for number, item in enumerate(results, start=1)
    )
    answer = ask_agent(
        agents,
        "supplier_discovery",
        Shortlist,
        {"material": material, "region": region, "search_results": listing},
        settings,
    )
    # Keep only picks that point to a real search result, one per website.
    picks: dict[str, tuple[str, str]] = {}
    for pick in answer.suppliers:
        if 1 <= pick.result_number <= len(results):
            website = results[pick.result_number - 1].website
            picks.setdefault(website.host or "", (pick.company_name, str(website)))
    if not picks:
        raise NoSuppliersError("None of the search results was picked as a supplier.")
    return list(picks.values())


def audit_material(
    material: str,
    region: str,
    settings: AppSettings,
    event_handler: AuditEventHandler | None = None,
) -> ComplianceReport:
    """Search, scrape, audit and write the report. The code calls the tools, not the model."""
    agents = build_agents(settings)
    scraper = ScrapeSovereignTool(
        api_key=settings.firecrawl_api_key,
        timeout_seconds=settings.request_timeout_seconds,
        max_retries=settings.tool_max_retries,
        failure_threshold=settings.circuit_breaker_failure_threshold,
        recovery_seconds=settings.circuit_breaker_recovery_seconds,
        markdown_max_chars=settings.scrape_markdown_max_chars,
        evidence_snippet_max_chars=settings.scrape_evidence_snippet_max_chars,
    )

    _emit_event(event_handler, "search", f"Searching suppliers for {material} in {region}")
    suppliers: list[SupplierComplianceReport] = []
    checked: dict[str, dict[str, ComplianceCriterion]] = {}
    for name, url in _shortlist(agents, material, region, settings):
        _emit_event(event_handler, "audit", f"Checking {name} ({url})")
        pages = _collect_pages(url, material, region, scraper, settings, event_handler)
        address = find_german_address([pages["imprint"]] if "imprint" in pages else [])
        evidence = collect_evidence(
            [page for topic, page in pages.items() if topic != "imprint"]
        )
        audit = None
        if any(evidence.values()):
            audit = ask_agent(
                agents,
                "audit_supplier",
                SupplierAudit,
                {"supplier": name, "evidence": format_evidence(evidence)},
                settings,
            )
        criteria = check_audit(audit, evidence)
        finding = describe_findings(name, criteria)
        checked[name] = criteria
        advice = ask_agent(
            agents,
            "supplier_recommendation",
            Recommendation,
            {"material": material, "findings": finding},
            settings,
        )
        suppliers.append(
            SupplierComplianceReport.model_validate(
                {
                    "supplier_name": name,
                    "supplier_url": url,
                    "german_address": address,
                    "material": material,
                    "region": region,
                    **criteria,
                    "overall_status": overall_status(criteria),
                    "confidence_score": verified_share(criteria),
                    "risk_flags": [flag for flag in advice.risk_flags if flag.strip()]
                    + ([] if address else ["No German address found on the website"]),
                    "recommendation_de": advice.recommendation_de,
                    "recommendation_en": advice.recommendation_en,
                }
            )
        )

    summary_de, summary_en = summarize(material, checked)
    return ComplianceReport(
        material=material,
        region=region,
        suppliers=suppliers,
        executive_summary_de=summary_de,
        executive_summary_en=summary_en,
    )


def _deterministic_fallback(
    *,
    material: str,
    region: str,
    reason: str,
    errors: list[str],
    raw_result: Any,
) -> dict[str, Any]:
    """Return a stable fallback payload when output is not schema-compliant."""
    if isinstance(raw_result, str):
        raw_preview = raw_result[:1000]
    elif isinstance(raw_result, dict):
        raw_preview = json.dumps(raw_result, ensure_ascii=True)[:1000]
    else:
        raw_preview = str(raw_result)[:1000]

    return {
        "status": "warning",
        "type": "non_compliant_output",
        "material": material,
        "region": region,
        "reason": reason,
        "errors": errors[:5],
        "raw_result_preview": raw_preview,
        "generated_at": datetime.now(UTC).isoformat(),
    }


def run_audit(
    material: str,
    region: str,
    settings: AppSettings | None = None,
    event_handler: AuditEventHandler | None = None,
) -> ComplianceReport | dict[str, Any]:
    """Run a full audit. Returns a report, or a warning payload if no valid report was produced."""
    started = perf_counter()
    run_id = uuid4().hex
    resolved_settings = settings or get_settings()
    resolved_model = _resolve_llm_model(resolved_settings.default_model)
    key = _cache_key(material, region)

    def record(*, cache_hit: bool, fallback: bool, source: str) -> None:
        duration_ms = (perf_counter() - started) * 1000
        _record_telemetry(duration_ms=duration_ms, cache_hit=cache_hit, fallback=fallback)
        _persist_telemetry_event(
            settings=resolved_settings,
            run_id=run_id,
            material=material,
            region=region,
            duration_ms=duration_ms,
            cache_hit=cache_hit,
            fallback=fallback,
            source=source,
            event_handler=event_handler,
        )

    def fail(reason: str, errors: list[str], raw_result: Any, source: str) -> dict[str, Any]:
        # Failures are not cached, so the next attempt runs again.
        record(cache_hit=False, fallback=True, source=source)
        return _deterministic_fallback(
            material=material,
            region=region,
            reason=reason,
            errors=errors,
            raw_result=raw_result,
        )

    _evict_expired_cache(resolved_settings.cache_ttl_seconds)
    cached = _cache_get(key)
    if cached is not None:
        _emit_event(event_handler, "cache", "Cache hit for material-region request")
        record(cache_hit=True, fallback=False, source="cache")
        return cached

    _emit_event(event_handler, "cache", "Cache miss for material-region request")

    if _is_llm_runner_circuit_open():
        reason = (
            "Local LLM runner is temporarily marked unhealthy after recent "
            "runner-stop failures. Skipping crew kickoff until recovery window ends."
        )
        _emit_event(event_handler, "preflight", reason, "warning")
        return fail(reason, ["preflight_error: llm_runner_circuit_open"], reason, "preflight")

    if resolved_settings.llm_preflight_enabled:
        healthy, reason = _check_ollama_model_health(
            base_url=str(resolved_settings.ollama_base_url),
            model_name=_extract_model_name(resolved_model),
            timeout_seconds=resolved_settings.llm_preflight_timeout_seconds,
        )
        if not healthy:
            _emit_event(event_handler, "preflight", reason, "warning")
            return fail(
                f"LLM preflight failed: {reason}",
                ["preflight_error: ollama_unhealthy_or_model_unavailable"],
                reason,
                "preflight",
            )

    try:
        report = audit_material(material, region, resolved_settings, event_handler)
        _register_llm_runner_success()
    except (InvalidAnswerError, NoSuppliersError, ValidationError) as exc:
        _emit_event(event_handler, "fallback", str(exc), "warning")
        return fail(f"No valid report: {exc}", [type(exc).__name__], str(exc), "crew")
    except Exception as exc:  # noqa: BLE001
        error_text = str(exc)
        if resolved_settings.llm_sanitize_error_labels:
            error_text = _sanitize_llm_error_text(error_text)

        if _is_model_runner_stopped_error(error_text):
            _register_llm_runner_failure(
                threshold=resolved_settings.llm_runner_failure_threshold,
                recovery_seconds=resolved_settings.llm_runner_recovery_seconds,
            )

        error_name = type(exc).__name__
        _emit_event(event_handler, "execute", f"Crew execution failed: {error_name}", "warning")
        return fail(
            f"Crew execution failed: {error_name}: {error_text}",
            [f"execution_error: {error_name}"],
            error_text,
            "crew",
        )

    _emit_event(event_handler, "complete", "Validated ComplianceReport schema")
    _cache_put(key=key, report=report, max_entries=resolved_settings.cache_max_entries)
    record(cache_hit=False, fallback=False, source="crew")
    return report
