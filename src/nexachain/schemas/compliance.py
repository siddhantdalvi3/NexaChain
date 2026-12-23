"""Structured output schemas for LkSG supplier audits."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, HttpUrl, field_validator, model_validator


class AuditStatus(StrEnum):
    """Allowed audit status values."""

    PASS = "Pass"
    FAIL = "Fail"
    WARNING = "Warning"


class EvidenceItem(BaseModel):
    """Evidence trace for a compliance finding."""

    title: str
    source_url: HttpUrl | None = None
    issuer: str | None = None
    excerpt: str
    source_confidence: float = Field(ge=0.0, le=1.0, default=0.5)

    @field_validator("title", "excerpt", mode="before")
    @classmethod
    def enforce_non_empty_text(cls, value: object) -> str:
        if value is None:
            raise ValueError("Evidence text fields must not be null.")
        if not isinstance(value, str):
            raise ValueError("Evidence text fields must be strings.")
        normalized = value.strip()
        if not normalized:
            raise ValueError("Evidence text fields must not be blank.")
        return normalized

    @model_validator(mode="after")
    def enforce_evidence_provenance(self) -> EvidenceItem:
        issuer = (self.issuer or "").strip()
        if self.source_url is None and not issuer:
            raise ValueError(
                "Evidence item requires source_url or issuer for provenance.")
        return self


class ComplianceCriterion(BaseModel):
    """Single criterion evaluation for one supplier."""

    criterion: str
    status: AuditStatus
    rationale: str
    evidence: list[EvidenceItem] = Field(default_factory=list)

    @field_validator("criterion", "rationale", mode="before")
    @classmethod
    def enforce_required_text(cls, value: object) -> str:
        if value is None:
            raise ValueError("Criterion fields must not be null.")
        if not isinstance(value, str):
            raise ValueError("Criterion fields must be strings.")
        normalized = value.strip()
        if not normalized:
            raise ValueError("Criterion fields must not be blank.")
        return normalized

    @field_validator("status", mode="before")
    @classmethod
    def enforce_status_not_null(cls, value: object) -> object:
        if value is None:
            raise ValueError("status must not be null.")
        return value

    @model_validator(mode="after")
    def enforce_pass_evidence(self) -> ComplianceCriterion:
        if self.status == AuditStatus.PASS and not self.evidence:
            raise ValueError(
                "Pass status requires at least one evidence item.")
        return self


class SupplierComplianceReport(BaseModel):
    """Audit record for one supplier."""

    supplier_name: str
    supplier_url: HttpUrl | None = None
    german_address: str | None = None
    material: str
    region: str

    carbon_footprint: ComplianceCriterion
    human_rights_policy: ComplianceCriterion
    iso_certifications: ComplianceCriterion

    overall_status: AuditStatus
    confidence_score: float = Field(ge=0.0, le=1.0)
    risk_flags: list[str] = Field(default_factory=list)
    auditor_notes: str = ""

    recommendation_de: str
    recommendation_en: str

    @field_validator(
        "supplier_name",
        "material",
        "region",
        "recommendation_de",
        "recommendation_en",
        mode="before",
    )
    @classmethod
    def enforce_non_null_text_fields(cls, value: object) -> str:
        if value is None:
            raise ValueError("Supplier report text fields must not be null.")
        if not isinstance(value, str):
            raise ValueError("Supplier report text fields must be strings.")
        normalized = value.strip()
        if not normalized:
            raise ValueError("Supplier report text fields must not be blank.")
        return normalized

    @field_validator("overall_status", mode="before")
    @classmethod
    def enforce_overall_status_not_null(cls, value: object) -> object:
        if value is None:
            raise ValueError("overall_status must not be null.")
        return value

    @field_validator("risk_flags", mode="before")
    @classmethod
    def enforce_risk_flags_shape(cls, value: object) -> object:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("risk_flags must be a list of strings.")
        for item in value:
            if item is None:
                raise ValueError("risk_flags entries must not be null.")
            if not isinstance(item, str):
                raise ValueError("risk_flags entries must be strings.")
            if not item.strip():
                raise ValueError("risk_flags entries must not be blank.")
        return value

    @model_validator(mode="after")
    def enforce_overall_status(self) -> SupplierComplianceReport:
        criterion_statuses = {
            self.carbon_footprint.status,
            self.human_rights_policy.status,
            self.iso_certifications.status,
        }

        if AuditStatus.FAIL in criterion_statuses and self.overall_status != AuditStatus.FAIL:
            raise ValueError(
                "Overall status must be Fail when any criterion is Fail.")
        if (self.overall_status == AuditStatus.PASS
                and AuditStatus.WARNING in criterion_statuses):
            raise ValueError(
                "Overall status cannot be Pass when any criterion is Warning.")

        return self


class ComplianceReport(BaseModel):
    """Final structured LkSG audit report."""

    material: str
    region: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    suppliers: list[SupplierComplianceReport] = Field(min_length=1)

    executive_summary_de: str
    executive_summary_en: str

    @property
    def pass_rate(self) -> float:
        """Return fraction of suppliers with overall Pass."""
        if not self.suppliers:
            return 0.0
        passed = sum(1 for supplier in self.suppliers
                     if supplier.overall_status == AuditStatus.PASS)
        return passed / len(self.suppliers)
