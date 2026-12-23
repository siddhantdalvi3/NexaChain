"""Small forms the language model fills in, one per agent step.

Local models are unreliable with deeply nested, cross-validated schemas. These forms only ask for
what the model has to judge. Everything else in the final report is derived in code.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from nexachain.schemas.compliance import AuditStatus


class ShortlistItem(BaseModel):
    """One company picked from the search results."""

    result_number: int = Field(description="Number of the search result")
    company_name: str


class Shortlist(BaseModel):
    """Answer of the sourcing agent."""

    suppliers: list[ShortlistItem] = Field(max_length=3)


class CriterionDraft(BaseModel):
    """Finding for one criterion, with the line that supports it."""

    status: AuditStatus
    rationale: str
    line_number: int = Field(description="Number of the line that supports this, or 0")


class SupplierAudit(BaseModel):
    """Answer of the auditor for one supplier."""

    carbon_footprint: CriterionDraft
    human_rights_policy: CriterionDraft
    iso_certifications: CriterionDraft


class Recommendation(BaseModel):
    """Recommendation for one supplier."""

    risk_flags: list[str]
    recommendation_de: str
    recommendation_en: str
