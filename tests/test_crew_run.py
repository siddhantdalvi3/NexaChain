"""Tests for crew run normalization and fallback behavior."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

import nexachain.crew as crew_module
from nexachain.config.settings import AppSettings
from nexachain.schemas.compliance import ComplianceReport
from nexachain.schemas.draft import Recommendation, Shortlist, SupplierAudit
from tools.scrape_sovereign_tool import ScrapeSovereignResult
from tools.search_tools import SupplierSearchResponse


@pytest.fixture(autouse=True)
def _reset_runtime_state() -> None:
    crew_module.reset_runtime_state()


IMPRINT = "https://ecosteel.de/impressum"
PAGE_TEXT = "Unser Werk ist nach ISO 14001 zertifiziert. {Hinweis}"


class _FakeServices:
    """Stands in for Serper, Firecrawl and the language model."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.answers: dict[type[BaseModel], Any] = {
            Shortlist: {"suppliers": [{"result_number": 2, "company_name": "EcoSteel GmbH"}]},
            SupplierAudit: {
                "carbon_footprint": _finding("Pass", 4),
                "human_rights_policy": _finding("Warning", 0),
                "iso_certifications": _finding("Pass", 1),
            },
            Recommendation: {
                "risk_flags": ["No carbon data found"],
                "recommendation_de": "Geeignet nach Rückfrage.",
                "recommendation_en": "Suitable after follow-up.",
            },
        }
        self.inputs: list[tuple[str, dict[str, str]]] = []
        self.searches = 0
        self.page_text = PAGE_TEXT
        self.imprint = "Werkstr. 1, D-70173 Stuttgart"
        monkeypatch.setattr(crew_module, "ask_agent", self.ask)
        monkeypatch.setattr(crew_module, "search_german_companies", self.search)
        monkeypatch.setattr(crew_module.ScrapeSovereignTool, "scrape", self.scrape)

    def ask(self, _agents: Any, task: str, form: type[BaseModel], inputs: Any, _s: Any) -> Any:
        self.inputs.append((task, inputs))
        answer = self.answers[form]
        if isinstance(answer, Exception):
            raise answer
        return form.model_validate(answer)

    def search(self, query: str | None = None, **_kwargs: Any) -> SupplierSearchResponse:
        if query:
            assert query.startswith("site:ecosteel.de ")
            suppliers = []
            if "Impressum" in query:
                suppliers = [{"name": "Impressum", "website": IMPRINT, "source_rank": 1}]
            return SupplierSearchResponse.model_validate(
                {"query": query, "material": "m", "region": "r", "suppliers": suppliers})
        self.searches += 1
        return SupplierSearchResponse.model_validate({
            "query": "q", "material": "m", "region": "r",
            "suppliers": [
                {"name": "Directory", "website": "https://list.de", "source_rank": 1},
                {"name": "EcoSteel", "website": "https://ecosteel.de/iso", "source_rank": 2},
            ],
        })

    def scrape(self, url: str) -> ScrapeSovereignResult:
        text = self.imprint if url == IMPRINT else self.page_text
        warnings = [] if text else [{"code": "empty_markdown", "message": "Empty."}]
        return ScrapeSovereignResult.model_validate(
            {"url": url, "markdown": text, "warnings": warnings})


@pytest.fixture
def services(monkeypatch: pytest.MonkeyPatch) -> _FakeServices:
    return _FakeServices(monkeypatch)


def _finding(status: str, line_number: int) -> dict[str, Any]:
    return {"status": status, "rationale": f"Reason {line_number}.", "line_number": line_number}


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


def _run(region: str = "Bavaria", **kwargs: Any) -> Any:
    settings = kwargs.pop("settings", None) or _test_settings(persist_telemetry=False)
    return crew_module.run_audit("Green Steel", region, settings=settings, **kwargs)


def test_report_uses_the_search_result_and_only_verified_findings(
        services: _FakeServices) -> None:
    report = _run()

    assert isinstance(report, ComplianceReport)
    supplier = report.suppliers[0]
    assert str(supplier.supplier_url) == "https://ecosteel.de/iso"
    assert supplier.iso_certifications.status == "Pass"
    assert supplier.carbon_footprint.status == "Warning"
    assert supplier.overall_status == "Warning"
    assert supplier.confidence_score == 0.33
    assert supplier.german_address == "70173 Stuttgart"
    assert supplier.risk_flags == ["No carbon data found"]
    assert report.executive_summary_en == (
        "1 suppliers checked for Green Steel. EcoSteel GmbH: Carbon footprint Warning, "
        "Human rights policy Warning, ISO certifications Pass."
    )

    for task, inputs in services.inputs:
        if task == "supplier_recommendation":
            assert "ISO 14001" in inputs["findings"]
            assert "Reason 4" not in inputs["findings"]


def test_unreadable_page_is_not_sent_to_the_auditor(services: _FakeServices) -> None:
    services.page_text = ""
    services.imprint = "4020 Linz, Austria"
    report = _run()

    assert isinstance(report, ComplianceReport)
    assert report.suppliers[0].confidence_score == 0
    assert report.suppliers[0].german_address is None
    assert "No German address found on the website" in report.suppliers[0].risk_flags
    assert "audit_supplier" not in [task for task, _ in services.inputs]


@pytest.mark.parametrize("number", [0, 3])
def test_picks_outside_the_search_results_are_rejected(
        services: _FakeServices, number: int) -> None:
    services.answers[Shortlist] = {
        "suppliers": [{"result_number": number, "company_name": "Invented AG"}]
    }
    result = _run()

    assert isinstance(result, dict)
    assert result["errors"] == ["NoSuppliersError"]


def test_failures_are_not_cached_but_reports_are(services: _FakeServices) -> None:
    valid = services.answers[Recommendation]
    services.answers[Recommendation] = crew_module.InvalidAnswerError("not JSON")
    assert isinstance(_run(), dict)

    services.answers[Recommendation] = valid
    assert isinstance(_run(), ComplianceReport)
    assert isinstance(_run(), ComplianceReport)
    assert services.searches == 2

    snapshot = crew_module.get_telemetry_snapshot()
    assert snapshot["total_runs"] == 3
    assert snapshot["cache_hits"] == 1
    assert snapshot["fallback_runs"] == 1


def test_run_audit_persists_telemetry_record(services: _FakeServices, tmp_path) -> None:
    path = tmp_path / "telemetry.jsonl"
    _run(settings=_test_settings(persist_telemetry=True, telemetry_log_path=str(path)))

    rows = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["material"] == "Green Steel"
    assert rows[0]["fallback"] is False


def test_runner_crash_blocks_the_next_run(services: _FakeServices) -> None:
    services.answers[Shortlist] = RuntimeError(
        "OpenAI API call failed: model runner has unexpectedly stopped")
    first = _run()
    second = _run("Hesse")

    assert "Local LLM API call failed" in first["reason"]
    assert "temporarily marked unhealthy" in second["reason"]


class _FakeCrew:
    raw = ""
    description = ""

    def __init__(self, tasks: list[Any], **_kwargs: Any) -> None:
        _FakeCrew.description = tasks[0].description

    def kickoff(self) -> Any:
        return SimpleNamespace(pydantic=None, raw=self.raw)


def test_ask_agent_reads_fenced_json_and_keeps_braces_in_page_text(monkeypatch) -> None:
    settings = _test_settings(persist_telemetry=False)
    agents = crew_module.build_agents(settings)
    monkeypatch.setattr(crew_module, "Crew", _FakeCrew)
    inputs = {"supplier": "EcoSteel", "evidence": PAGE_TEXT}
    finding = _finding("Warning", 0)
    answer = dict.fromkeys(
        ("carbon_footprint", "human_rights_policy", "iso_certifications"), finding)

    _FakeCrew.raw = f"Result:\n```json\n{json.dumps(answer)}\n```"
    audit = crew_module.ask_agent(agents, "audit_supplier", SupplierAudit, inputs, settings)
    assert audit.iso_certifications.status == "Warning"
    assert "{Hinweis}" in _FakeCrew.description

    _FakeCrew.raw = "no JSON"
    with pytest.raises(crew_module.InvalidAnswerError):
        crew_module.ask_agent(agents, "audit_supplier", SupplierAudit, inputs, settings)


def test_resolve_llm_model_forces_ollama_for_openai_inputs() -> None:
    assert crew_module._resolve_llm_model("gpt-4o-mini") == "ollama/mistral:latest"
    assert crew_module._resolve_llm_model("openai/gpt-4.1") == "ollama/mistral:latest"
