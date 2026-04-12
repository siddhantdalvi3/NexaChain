"""Tests for crew run normalization and fallback behavior."""

from __future__ import annotations

import json
from typing import Any

import pytest

import nexachain.crew as crew_module
from nexachain.config.settings import AppSettings
from nexachain.schemas.compliance import ComplianceReport


class _FakeCrew:

    def __init__(self, result: Any) -> None:
        self._result = result

    def kickoff(self, inputs: dict[str, str]) -> Any:
        assert "material" in inputs
        assert "region" in inputs
        return self._result


@pytest.fixture(autouse=True)
def _reset_runtime_state() -> None:
    crew_module.reset_runtime_state()


def _valid_report_payload() -> dict[str, Any]:
    return {
        "material":
        "Green Steel",
        "region":
        "Baden-Wuerttemberg",
        "suppliers": [{
            "supplier_name": "EcoSteel GmbH",
            "supplier_url": "https://ecosteel.de",
            "material": "Green Steel",
            "region": "Baden-Wuerttemberg",
            "carbon_footprint": {
                "criterion":
                "Carbon Footprint",
                "status":
                "Pass",
                "rationale":
                "Public emissions disclosure available.",
                "evidence": [{
                    "title": "Sustainability report",
                    "source_url": "https://ecosteel.de/sustainability",
                    "excerpt": "CO2 reduction targets disclosed.",
                    "source_confidence": 0.9,
                }],
            },
            "human_rights_policy": {
                "criterion":
                "Human Rights Policy",
                "status":
                "Pass",
                "rationale":
                "Human rights policy published.",
                "evidence": [{
                    "title": "Human rights policy",
                    "source_url": "https://ecosteel.de/human-rights",
                    "excerpt": "Policy commits to due diligence.",
                    "source_confidence": 0.9,
                }],
            },
            "iso_certifications": {
                "criterion":
                "ISO Certifications",
                "status":
                "Warning",
                "rationale":
                "ISO 14001 found, ISO 45001 not confirmed.",
                "evidence": [{
                    "title": "Certification page",
                    "source_url": "https://ecosteel.de/certs",
                    "excerpt": "ISO 14001 listed.",
                    "source_confidence": 0.7,
                }],
            },
            "overall_status": "Warning",
            "confidence_score": 0.78,
            "risk_flags": ["Missing ISO 45001 confirmation"],
            "auditor_notes": "Manual verification recommended.",
            "recommendation_de": "Geeignet mit Nachverfolgung.",
            "recommendation_en": "Suitable with follow-up checks.",
        }],
        "executive_summary_de":
        "Lieferant ist nutzbar, aber Nachweise sind teilweise unvollstaendig.",
        "executive_summary_en":
        "Supplier is usable but evidence is partially incomplete.",
    }


def _test_settings(
    *,
    persist_telemetry: bool,
    telemetry_log_path: str = "output/test-telemetry.jsonl",
) -> AppSettings:
    return AppSettings(
        persist_telemetry=persist_telemetry,
        telemetry_log_path=telemetry_log_path,
        persist_review_audit=False,
        llm_preflight_enabled=False,
    )


def test_run_audit_validates_schema_payload(monkeypatch) -> None:
    fake_crew = _FakeCrew(_valid_report_payload())
    monkeypatch.setattr(
        crew_module,
        "create_crew",
        lambda material, region, settings=None: fake_crew,
    )

    result = crew_module.run_audit(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        settings=_test_settings(persist_telemetry=False),
    )

    assert isinstance(result, ComplianceReport)
    assert result.suppliers[0].supplier_name == "EcoSteel GmbH"


def test_run_audit_returns_deterministic_fallback(monkeypatch) -> None:
    fake_crew = _FakeCrew("plain text output that is not JSON")
    monkeypatch.setattr(
        crew_module,
        "create_crew",
        lambda material, region, settings=None: fake_crew,
    )

    events: list[tuple[str, str, str]] = []

    def event_handler(stage: str, message: str, severity: str) -> None:
        events.append((stage, message, severity))

    result = crew_module.run_audit(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        settings=_test_settings(persist_telemetry=False),
        event_handler=event_handler,
    )

    assert isinstance(result, dict)
    assert result["type"] == "non_compliant_output"
    assert result["status"] == "warning"
    assert any(stage == "fallback" for stage, _message, _severity in events)


def test_run_audit_uses_cache_for_repeated_requests(monkeypatch) -> None:
    calls = {"count": 0}

    def build_fake_crew(material: str,
                        region: str,
                        settings=None) -> _FakeCrew:  # noqa: ANN001
        assert material == "Green Steel"
        assert region == "Baden-Wuerttemberg"
        calls["count"] += 1
        return _FakeCrew(_valid_report_payload())

    monkeypatch.setattr(crew_module, "create_crew", build_fake_crew)

    settings = _test_settings(persist_telemetry=False)
    first = crew_module.run_audit(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        settings=settings,
    )
    second = crew_module.run_audit(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        settings=settings,
    )

    assert isinstance(first, ComplianceReport)
    assert isinstance(second, ComplianceReport)
    assert calls["count"] == 1

    snapshot = crew_module.get_telemetry_snapshot()
    assert snapshot["total_runs"] == 2
    assert snapshot["cache_hits"] == 1
    assert snapshot["cache_misses"] == 1


def test_run_audit_persists_telemetry_record(monkeypatch, tmp_path) -> None:
    fake_crew = _FakeCrew(_valid_report_payload())
    monkeypatch.setattr(
        crew_module,
        "create_crew",
        lambda material, region, settings=None: fake_crew,
    )

    telemetry_path = tmp_path / "telemetry.jsonl"
    settings = _test_settings(
        persist_telemetry=True,
        telemetry_log_path=str(telemetry_path),
    )

    result = crew_module.run_audit(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        settings=settings,
    )

    assert isinstance(result, ComplianceReport)
    assert telemetry_path.exists()

    rows = telemetry_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 1
    payload = json.loads(rows[0])
    assert payload["material"] == "Green Steel"
    assert payload["region"] == "Baden-Wuerttemberg"
    assert payload["cache_hit"] is False
    assert payload["fallback"] is False


def test_resolve_llm_model_forces_ollama_for_openai_inputs() -> None:
    assert crew_module._resolve_llm_model(
        "gpt-4o-mini") == "ollama/llama3.2:latest"
    assert crew_module._resolve_llm_model(
        "openai/gpt-4.1") == "ollama/llama3.2:latest"


def test_coerce_tool_url_arg_accepts_nested_url_mapping() -> None:
    value = {"url": {"url": "https://example.com/sustainability"}}
    assert crew_module._coerce_tool_url_arg(
        value) == "https://example.com/sustainability"


def test_coerce_tool_url_arg_rejects_schema_shape_without_url() -> None:
    value = {"type": "string"}
    assert crew_module._coerce_tool_url_arg(value) is None


def test_run_audit_opens_llm_runner_circuit_after_runner_stop_error(
        monkeypatch) -> None:

    class _FailingCrew:

        def kickoff(self, inputs: dict[str, str]) -> Any:
            assert "material" in inputs
            assert "region" in inputs
            raise RuntimeError(
                "OpenAI API call failed: Error code: 500 - "
                "{'error': {'message': 'model runner has unexpectedly stopped'}}"
            )

    monkeypatch.setattr(
        crew_module,
        "create_crew",
        lambda material, region, settings=None: _FailingCrew(),
    )

    settings = AppSettings(
        persist_telemetry=False,
        persist_review_audit=False,
        llm_preflight_enabled=False,
        llm_runner_failure_threshold=1,
        llm_runner_recovery_seconds=300,
        llm_sanitize_error_labels=True,
    )

    first = crew_module.run_audit(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        settings=settings,
    )
    second = crew_module.run_audit(
        material="Green Steel",
        region="Bavaria",
        settings=settings,
    )

    assert isinstance(first, dict)
    assert "Local LLM API call failed" in first["reason"]
    assert isinstance(second, dict)
    assert "temporarily marked unhealthy" in second["reason"]
