"""Crew assembly and execution for NexaChain AI."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import httpx
import yaml
from crewai import Agent, Crew, Process, Task
from crewai.tools import tool
from pydantic import ValidationError

from nexachain.config.settings import AppSettings, get_settings
from nexachain.persistence import append_jsonl_record
from nexachain.schemas.compliance import ComplianceReport

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.scrape_sovereign_tool import ScrapeSovereignTool  # noqa: E402
from tools.search_tools import search_german_companies  # noqa: E402

EXPECTED_TASK_SEQUENCE = (
    "supplier_discovery",
    "audit_suppliers",
    "procurement_recommendation",
)

AuditEventHandler = Callable[[str, str, str], None]


@dataclass
class _CacheEntry:
    created_at: datetime
    kind: str
    payload: dict[str, Any]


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


def _cache_get(
        key: tuple[str, str]) -> ComplianceReport | dict[str, Any] | None:
    entry = _RUN_CACHE.get(key)
    if entry is None:
        return None

    if entry.kind == "report":
        try:
            return ComplianceReport.model_validate(entry.payload)
        except ValidationError:
            _RUN_CACHE.pop(key, None)
            return None

    return dict(entry.payload)


def _cache_put(
    *,
    key: tuple[str, str],
    result: ComplianceReport | dict[str, Any],
    max_entries: int,
) -> None:
    if isinstance(result, ComplianceReport):
        kind = "report"
        payload = result.model_dump(mode="json")
    else:
        kind = "fallback"
        payload = dict(result)

    _RUN_CACHE[key] = _CacheEntry(
        created_at=datetime.now(UTC),
        kind=kind,
        payload=payload,
    )

    if len(_RUN_CACHE) <= max_entries:
        return

    oldest_key = min(_RUN_CACHE,
                     key=lambda item_key: _RUN_CACHE[item_key].created_at)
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
        return "ollama/llama3.2:latest"

    if normalized.startswith("ollama/"):
        return normalized

    if normalized.startswith("openai/") or normalized.startswith("gpt-"):
        return "ollama/llama3.2:latest"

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


def _coerce_tool_url_arg(value: Any) -> str | None:
    """Coerce tool input value into URL string when possible."""
    if isinstance(value, str):
        candidate = value.strip()
        return candidate or None

    if isinstance(value, dict):
        for key in ("url", "link", "website", "source_url"):
            child = value.get(key)
            if isinstance(child, str):
                candidate = child.strip()
                if candidate:
                    return candidate
            if isinstance(child, dict):
                nested = _coerce_tool_url_arg(child)
                if nested:
                    return nested

    return None


def build_agents(settings: AppSettings | None = None) -> dict[str, Agent]:
    """Create agents from YAML configuration."""
    resolved_settings = settings or get_settings()
    config = _load_yaml_file(CONFIG_DIR / "agents.yaml")
    scrape_tool = ScrapeSovereignTool(
        api_key=resolved_settings.firecrawl_api_key,
        timeout_seconds=resolved_settings.request_timeout_seconds,
        max_retries=resolved_settings.tool_max_retries,
        failure_threshold=resolved_settings.circuit_breaker_failure_threshold,
        recovery_seconds=resolved_settings.circuit_breaker_recovery_seconds,
        markdown_max_chars=resolved_settings.scrape_markdown_max_chars,
        evidence_snippet_max_chars=resolved_settings.
        scrape_evidence_snippet_max_chars,
    )
    resolved_llm = _resolve_llm_model(resolved_settings.default_model)
    if resolved_llm.startswith("ollama/"):
        os.environ["OLLAMA_API_BASE"] = str(resolved_settings.ollama_base_url)
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ.pop("OPENAI_BASE_URL", None)

    @tool("search_german_companies")
    def configured_supplier_search(
        material: str,
        region: str,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Search German suppliers for a material and region."""
        response = search_german_companies(
            material=material,
            region=region,
            limit=limit,
            timeout_seconds=resolved_settings.request_timeout_seconds,
            max_retries=resolved_settings.tool_max_retries,
            failure_threshold=resolved_settings.
            circuit_breaker_failure_threshold,
            recovery_seconds=resolved_settings.
            circuit_breaker_recovery_seconds,
            snippet_max_chars=resolved_settings.search_snippet_max_chars,
        )

        slim_suppliers: list[dict[str, Any]] = []
        for supplier in response.suppliers:
            slim_suppliers.append({
                "name":
                supplier.name,
                "website":
                str(supplier.website),
                "snippet":
                supplier.snippet,
                "sustainability_hint":
                supplier.sustainability_hint,
            })

        return {
            "suppliers": slim_suppliers,
            "warnings": response.warnings,
        }

    @tool("scrape_supplier_site")
    def configured_scrape_site(url: Any) -> dict[str, Any]:
        """Scrape a supplier website and extract sustainability evidence snippets."""
        normalized_url = _coerce_tool_url_arg(url)
        if normalized_url is None:
            return {
                "error": "invalid_url_argument",
                "message":
                "Could not extract a valid URL string from tool arguments.",
                "received": str(url)[:300],
            }

        result = scrape_tool.scrape(normalized_url)
        return result.model_dump(mode="json")

    agent_map: dict[str, Agent] = {}

    for agent_name, item in config.items():
        if not isinstance(item, dict):
            continue

        tools: list[Any] = []
        if agent_name == "sourcing_specialist":
            tools.append(configured_supplier_search)
        if agent_name == "lksg_compliance_auditor":
            tools.append(configured_scrape_site)

        agent_map[agent_name] = Agent(
            role=str(item.get("role", "")),
            goal=str(item.get("goal", "")),
            backstory=str(item.get("backstory", "")),
            allow_delegation=bool(item.get("allow_delegation", False)),
            verbose=bool(item.get("verbose", False)),
            max_iter=resolved_settings.max_iterations,
            max_retry_limit=resolved_settings.agent_max_retry_limit,
            max_execution_time=resolved_settings.
            agent_max_execution_time_seconds,
            llm=resolved_llm,
            tools=tools,
        )

    return agent_map


def build_tasks(
    agents: dict[str, Agent],
    material: str,
    region: str,
) -> list[Task]:
    """Create tasks from YAML configuration."""
    config = _load_yaml_file(CONFIG_DIR / "tasks.yaml")
    missing_tasks = [
        name for name in EXPECTED_TASK_SEQUENCE if name not in config
    ]
    if missing_tasks:
        missing = ", ".join(missing_tasks)
        raise KeyError(f"Task config is missing required tasks: {missing}")

    tasks: list[Task] = []

    for task_name in EXPECTED_TASK_SEQUENCE:
        item = config.get(task_name)
        if not isinstance(item, dict):
            raise TypeError(f"Task config for {task_name} must be a mapping.")

        agent_key = str(item.get("agent", ""))
        task_agent = agents.get(agent_key)
        if task_agent is None:
            raise KeyError(
                f"Task {task_name} references unknown agent: {agent_key}")

        description = str(item.get("description", "")).format(
            material=material,
            region=region,
        )

        task_kwargs: dict[str, Any] = {
            "description": description,
            "expected_output": str(item.get("expected_output", "")),
            "agent": task_agent,
        }

        if task_name == "audit_suppliers" and tasks:
            task_kwargs["context"] = [tasks[0]]

        if task_name == "procurement_recommendation" and tasks:
            task_kwargs["context"] = [tasks[-1]]

        tasks.append(Task(**task_kwargs))

    return tasks


def _validate_report_candidate(
        candidate: Any) -> tuple[ComplianceReport | None, str | None]:
    """Try to coerce one candidate payload into ComplianceReport."""
    if candidate is None:
        return None, "candidate was empty"

    if isinstance(candidate, ComplianceReport):
        return candidate, None

    if isinstance(candidate, dict):
        try:
            return ComplianceReport.model_validate(candidate), None
        except ValidationError as exc:
            return None, f"dict payload failed schema validation: {exc.errors()[0]['msg']}"

    if isinstance(candidate, str):
        try:
            return ComplianceReport.model_validate_json(candidate), None
        except ValidationError:
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError as exc:
                return None, f"string payload was not JSON: {exc.msg}"

            if not isinstance(parsed, dict):
                return None, "JSON payload was not an object"

            try:
                return ComplianceReport.model_validate(parsed), None
            except ValidationError as exc:
                return None, f"JSON payload failed schema validation: {exc.errors()[0]['msg']}"

    return None, f"unsupported payload type: {type(candidate).__name__}"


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


def create_crew(
    material: str,
    region: str,
    settings: AppSettings | None = None,
) -> Crew:
    """Create a sequential CrewAI pipeline."""
    resolved_settings = settings or get_settings()
    agents = build_agents(resolved_settings)
    tasks = build_tasks(agents=agents, material=material, region=region)

    return Crew(
        agents=list(agents.values()),
        tasks=tasks,
        process=Process.sequential,
        verbose=resolved_settings.show_raw_thoughts,
    )


def run_audit(
    material: str,
    region: str,
    settings: AppSettings | None = None,
    event_handler: AuditEventHandler | None = None,
) -> ComplianceReport | dict[str, Any]:
    """Run a full crew audit and attempt schema validation."""
    started = perf_counter()
    run_id = uuid4().hex
    resolved_settings = settings or get_settings()
    resolved_model = _resolve_llm_model(resolved_settings.default_model)
    key = _cache_key(material, region)

    _evict_expired_cache(resolved_settings.cache_ttl_seconds)
    cached = _cache_get(key)
    if cached is not None:
        duration_ms = (perf_counter() - started) * 1000
        _emit_event(event_handler, "cache",
                    "Cache hit for material-region request")
        _record_telemetry(
            duration_ms=duration_ms,
            cache_hit=True,
            fallback=not isinstance(cached, ComplianceReport),
        )
        _persist_telemetry_event(
            settings=resolved_settings,
            run_id=run_id,
            material=material,
            region=region,
            duration_ms=duration_ms,
            cache_hit=True,
            fallback=not isinstance(cached, ComplianceReport),
            source="cache",
            event_handler=event_handler,
        )
        return cached

    _emit_event(event_handler, "cache",
                "Cache miss for material-region request")

    if resolved_settings.llm_preflight_enabled and resolved_model.startswith(
            "ollama/"):
        model_name = _extract_model_name(resolved_model)
        healthy, reason = _check_ollama_model_health(
            base_url=str(resolved_settings.ollama_base_url),
            model_name=model_name,
            timeout_seconds=resolved_settings.llm_preflight_timeout_seconds,
        )
        if not healthy:
            _emit_event(event_handler, "preflight", reason, "warning")
            fallback = _deterministic_fallback(
                material=material,
                region=region,
                reason=f"LLM preflight failed: {reason}",
                errors=[
                    "preflight_error: ollama_unhealthy_or_model_unavailable"
                ],
                raw_result=reason,
            )
            _cache_put(
                key=key,
                result=fallback,
                max_entries=resolved_settings.cache_max_entries,
            )
            duration_ms = (perf_counter() - started) * 1000
            _record_telemetry(
                duration_ms=duration_ms,
                cache_hit=False,
                fallback=True,
            )
            _persist_telemetry_event(
                settings=resolved_settings,
                run_id=run_id,
                material=material,
                region=region,
                duration_ms=duration_ms,
                cache_hit=False,
                fallback=True,
                source="preflight",
                event_handler=event_handler,
            )
            return fallback

    if _is_llm_runner_circuit_open():
        reason = (
            "Local LLM runner is temporarily marked unhealthy after recent "
            "runner-stop failures. Skipping crew kickoff until recovery window ends."
        )
        _emit_event(event_handler, "preflight", reason, "warning")
        fallback = _deterministic_fallback(
            material=material,
            region=region,
            reason=reason,
            errors=["preflight_error: llm_runner_circuit_open"],
            raw_result=reason,
        )
        _cache_put(
            key=key,
            result=fallback,
            max_entries=resolved_settings.cache_max_entries,
        )
        duration_ms = (perf_counter() - started) * 1000
        _record_telemetry(
            duration_ms=duration_ms,
            cache_hit=False,
            fallback=True,
        )
        _persist_telemetry_event(
            settings=resolved_settings,
            run_id=run_id,
            material=material,
            region=region,
            duration_ms=duration_ms,
            cache_hit=False,
            fallback=True,
            source="preflight",
            event_handler=event_handler,
        )
        return fallback

    _emit_event(event_handler, "setup", "Creating crew pipeline")
    crew = create_crew(material=material,
                       region=region,
                       settings=resolved_settings)

    _emit_event(event_handler, "execute", "Running CrewAI kickoff")
    try:
        result = crew.kickoff(inputs={"material": material, "region": region})
        _register_llm_runner_success()
    except Exception as exc:  # noqa: BLE001
        error_text = str(exc)
        if resolved_settings.llm_sanitize_error_labels:
            error_text = _sanitize_llm_error_text(error_text)

        if _is_model_runner_stopped_error(error_text):
            _register_llm_runner_failure(
                threshold=resolved_settings.llm_runner_failure_threshold,
                recovery_seconds=resolved_settings.llm_runner_recovery_seconds,
            )

        _emit_event(
            event_handler,
            "execute",
            f"Crew execution failed: {type(exc).__name__}",
            "warning",
        )
        fallback = _deterministic_fallback(
            material=material,
            region=region,
            reason=("Crew execution failed before output validation: "
                    f"{type(exc).__name__}: {error_text}"),
            errors=[f"execution_error: {type(exc).__name__}"],
            raw_result=error_text,
        )
        _cache_put(
            key=key,
            result=fallback,
            max_entries=resolved_settings.cache_max_entries,
        )
        duration_ms = (perf_counter() - started) * 1000
        _record_telemetry(
            duration_ms=duration_ms,
            cache_hit=False,
            fallback=True,
        )
        _persist_telemetry_event(
            settings=resolved_settings,
            run_id=run_id,
            material=material,
            region=region,
            duration_ms=duration_ms,
            cache_hit=False,
            fallback=True,
            source="crew",
            event_handler=event_handler,
        )
        return fallback

    _emit_event(event_handler, "normalize", "Normalizing CrewAI output")

    candidate_payloads = [
        result,
        getattr(result, "pydantic", None),
        getattr(result, "json_dict", None),
        getattr(result, "raw", None),
    ]

    validation_errors: list[str] = []
    for index, candidate in enumerate(candidate_payloads, start=1):
        report, error = _validate_report_candidate(candidate)
        if report is not None:
            duration_ms = (perf_counter() - started) * 1000
            _emit_event(event_handler, "complete",
                        "Validated ComplianceReport schema")
            _cache_put(
                key=key,
                result=report,
                max_entries=resolved_settings.cache_max_entries,
            )
            _record_telemetry(
                duration_ms=duration_ms,
                cache_hit=False,
                fallback=False,
            )
            _persist_telemetry_event(
                settings=resolved_settings,
                run_id=run_id,
                material=material,
                region=region,
                duration_ms=duration_ms,
                cache_hit=False,
                fallback=False,
                source="crew",
                event_handler=event_handler,
            )
            return report

        if error:
            validation_errors.append(f"candidate_{index}: {error}")

    _emit_event(
        event_handler,
        "fallback",
        "Returned deterministic fallback payload due to schema mismatch",
        "warning",
    )
    fallback = _deterministic_fallback(
        material=material,
        region=region,
        reason="Crew output did not match ComplianceReport schema",
        errors=validation_errors,
        raw_result=result,
    )
    _cache_put(
        key=key,
        result=fallback,
        max_entries=resolved_settings.cache_max_entries,
    )
    duration_ms = (perf_counter() - started) * 1000
    _record_telemetry(
        duration_ms=duration_ms,
        cache_hit=False,
        fallback=True,
    )
    _persist_telemetry_event(
        settings=resolved_settings,
        run_id=run_id,
        material=material,
        region=region,
        duration_ms=duration_ms,
        cache_hit=False,
        fallback=True,
        source="crew",
        event_handler=event_handler,
    )
    return fallback
