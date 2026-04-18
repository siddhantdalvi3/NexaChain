"""Tests for compliance report schema validation."""

from pydantic import ValidationError

from nexachain.schemas.compliance import (
    AuditStatus,
    ComplianceCriterion,
    ComplianceReport,
    EvidenceItem,
    SupplierComplianceReport,
)


def _criterion(status: AuditStatus) -> ComplianceCriterion:
    evidence = []
    if status == AuditStatus.PASS:
        evidence = [
            EvidenceItem(
                title="Policy Document",
                source_url="https://example.com/policy",
                excerpt="Policy excerpt",
                source_confidence=0.9,
            )
        ]

    return ComplianceCriterion(
        criterion="Criterion",
        status=status,
        rationale="Rationale",
        evidence=evidence,
    )


def test_pass_criterion_requires_evidence() -> None:
    try:
        ComplianceCriterion(
            criterion="Human Rights",
            status=AuditStatus.PASS,
            rationale="Meets requirement",
            evidence=[],
        )
    except ValidationError:
        return

    raise AssertionError(
        "Expected validation error for pass criterion without evidence")


def test_evidence_item_allows_issuer_without_source_url() -> None:
    criterion = ComplianceCriterion(
        criterion="Human Rights",
        status=AuditStatus.PASS,
        rationale="Evidence from certifying body",
        evidence=[
            EvidenceItem(
                title="Certificate Registry",
                issuer="TUV Rheinland",
                excerpt="ISO certification listed in registry.",
                source_confidence=0.8,
            )
        ],
    )

    assert criterion.evidence[0].issuer == "TUV Rheinland"


def test_evidence_item_requires_source_or_issuer() -> None:
    try:
        ComplianceCriterion(
            criterion="Carbon Footprint",
            status=AuditStatus.PASS,
            rationale="Evidence missing provenance",
            evidence=[
                EvidenceItem(
                    title="Unattributed statement",
                    excerpt="Company reports reduced emissions.",
                    source_confidence=0.4,
                )
            ],
        )
    except ValidationError:
        return

    raise AssertionError(
        "Expected validation error when evidence lacks source_url and issuer")


def test_overall_status_must_follow_criterion_failures() -> None:
    try:
        SupplierComplianceReport(
            supplier_name="Example GmbH",
            supplier_url="https://example.com",
            material="Green Steel",
            region="Baden-Wuerttemberg",
            carbon_footprint=_criterion(AuditStatus.FAIL),
            human_rights_policy=_criterion(AuditStatus.PASS),
            iso_certifications=_criterion(AuditStatus.PASS),
            overall_status=AuditStatus.PASS,
            confidence_score=0.7,
            recommendation_de="Empfehlung",
            recommendation_en="Recommendation",
        )
    except ValidationError:
        return

    raise AssertionError(
        "Expected validation error for invalid overall status")


def test_compliance_report_valid() -> None:
    report = ComplianceReport(
        material="Green Steel",
        region="Baden-Wuerttemberg",
        suppliers=[
            SupplierComplianceReport(
                supplier_name="Example GmbH",
                supplier_url="https://example.com",
                material="Green Steel",
                region="Baden-Wuerttemberg",
                carbon_footprint=_criterion(AuditStatus.PASS),
                human_rights_policy=_criterion(AuditStatus.WARNING),
                iso_certifications=_criterion(AuditStatus.PASS),
                overall_status=AuditStatus.WARNING,
                confidence_score=0.75,
                recommendation_de="Beobachten und verifizieren",
                recommendation_en="Monitor and verify",
            )
        ],
        executive_summary_de="Zusammenfassung",
        executive_summary_en="Summary",
    )

    assert report.pass_rate == 0.0


def test_criterion_rejects_null_status() -> None:
    try:
        ComplianceCriterion(
            criterion="Human Rights",
            status=None,
            rationale="Missing status",
            evidence=[],
        )
    except ValidationError:
        return

    raise AssertionError("Expected validation error for null criterion status")


def test_supplier_report_rejects_null_overall_status() -> None:
    try:
        SupplierComplianceReport(
            supplier_name="Example GmbH",
            supplier_url="https://example.com",
            material="Green Steel",
            region="Baden-Wuerttemberg",
            carbon_footprint=_criterion(AuditStatus.PASS),
            human_rights_policy=_criterion(AuditStatus.PASS),
            iso_certifications=_criterion(AuditStatus.PASS),
            overall_status=None,
            confidence_score=0.8,
            recommendation_de="Empfehlung",
            recommendation_en="Recommendation",
        )
    except ValidationError:
        return

    raise AssertionError(
        "Expected validation error for null supplier overall_status")


def test_supplier_report_rejects_blank_recommendation() -> None:
    try:
        SupplierComplianceReport(
            supplier_name="Example GmbH",
            supplier_url="https://example.com",
            material="Green Steel",
            region="Baden-Wuerttemberg",
            carbon_footprint=_criterion(AuditStatus.PASS),
            human_rights_policy=_criterion(AuditStatus.PASS),
            iso_certifications=_criterion(AuditStatus.PASS),
            overall_status=AuditStatus.PASS,
            confidence_score=0.85,
            recommendation_de="  ",
            recommendation_en="Recommendation",
        )
    except ValidationError:
        return

    raise AssertionError(
        "Expected validation error for blank recommendation field")
