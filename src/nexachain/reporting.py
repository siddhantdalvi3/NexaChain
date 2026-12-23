"""Find evidence on supplier pages and check the agents' findings against it."""

from __future__ import annotations

import re
from dataclasses import dataclass

from nexachain.schemas.compliance import AuditStatus, ComplianceCriterion, EvidenceItem
from nexachain.schemas.draft import CriterionDraft, SupplierAudit

MAX_LINES_PER_CRITERION = 5
MAX_LINE_CHARS = 300
FULL_SENTENCE_CHARS = 50

# Field name -> label and the pattern a line has to match to count as evidence.
CRITERIA: dict[str, tuple[str, re.Pattern[str]]] = {
    "carbon_footprint": (
        "Carbon footprint",
        re.compile(r"\bco2|carbon (footprint|neutral|emission)|emission|treibhausgas|greenhouse"),
    ),
    "human_rights_policy": (
        "Human rights policy",
        re.compile(
            r"menschenrecht|human rights|\blksg\b|lieferkettensorgfalt|supply chain due diligence"
            r"|code of conduct|verhaltenskodex"
        ),
    ),
    "iso_certifications": ("ISO certifications", re.compile(r"\biso[ -/]*\d{4,5}")),
}

_FENCED_BLOCK = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_MARKDOWN_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ])")
_GERMAN_ADDRESS = re.compile(
    r"(?<![\d+/-])(?:D[- ]{1,3})?(\d{5})\s+([A-ZÄÖÜ][a-zäöüß]+(?:[ -][A-ZÄÖÜ][a-zäöüß]+)?)"
)

_PHONE = re.compile(r"\+\d|\b(tel|fax|phone|fon)", re.IGNORECASE)


@dataclass(frozen=True)
class Page:
    """Text scraped from one URL."""

    url: str
    text: str


@dataclass(frozen=True)
class EvidenceLine:
    """One sentence that mentions a criterion, and the page it is from."""

    url: str
    text: str


Evidence = dict[str, list[EvidenceLine]]


def strip_code_fence(text: str) -> str:
    """Return the content of the first Markdown code block, or the text itself."""
    match = _FENCED_BLOCK.search(text)
    return (match.group(1) if match else text).strip()


def _clean(text: str) -> str:
    """Remove Markdown and use one spelling of CO2."""
    plain = _MARKDOWN_LINK.sub(r"\1", text).replace("₂", "2").replace("\\", "")
    plain = re.sub(r"[*`|]|^[\s#>-]+", " ", plain)
    plain = re.sub(r"\b(CO|co)[\s~_]+2\b~*", "CO2", plain)
    return " ".join(plain.split())


def _sentences(text: str) -> list[str]:
    return [
        sentence for line in text.splitlines() for sentence in _SENTENCE_END.split(_clean(line))
    ]


def collect_evidence(pages: list[Page]) -> Evidence:
    """Return the sentences that mention each criterion, full sentences first."""
    evidence: Evidence = {}
    for name, (_label, pattern) in CRITERIA.items():
        found: dict[str, EvidenceLine] = {}
        for page in pages:
            for sentence in _sentences(page.text):
                match = pattern.search(sentence.lower())
                if match:
                    start = max(0, match.end() - MAX_LINE_CHARS)
                    excerpt = sentence[start : start + MAX_LINE_CHARS]
                    found.setdefault(excerpt.lower(), EvidenceLine(page.url, excerpt))
        lines = sorted(found.values(), key=lambda line: len(line.text) < FULL_SENTENCE_CHARS)
        evidence[name] = lines[:MAX_LINES_PER_CRITERION]
    return evidence


def format_evidence(evidence: Evidence) -> str:
    """List the lines by criterion, numbered from 1."""
    blocks = []
    for name, lines in evidence.items():
        numbered = [f"{number}. {line.text}" for number, line in enumerate(lines, start=1)]
        blocks.append("\n".join([f"{CRITERIA[name][0]}:", *(numbered or ["(no lines found)"])]))
    return "\n\n".join(blocks)


def find_german_address(pages: list[Page]) -> str | None:
    """Return the first German postcode and town, for example "70173 Stuttgart"."""
    for page in pages:
        for line in page.text.splitlines():
            cleaned = _clean(line)
            match = _GERMAN_ADDRESS.search(cleaned)
            if match and not _PHONE.search(cleaned[: match.start()]):
                return f"{match.group(1)} {match.group(2)}"
    return None


def _check_criterion(
    name: str, draft: CriterionDraft | None, lines: list[EvidenceLine]
) -> ComplianceCriterion:
    label = CRITERIA[name][0]
    if draft is None or not 1 <= draft.line_number <= len(lines):
        # The model's own reasoning is dropped too, because nothing backs it up.
        return ComplianceCriterion(
            criterion=label,
            status=AuditStatus.WARNING,
            rationale="No supporting text was found on the pages checked.",
        )
    line = lines[draft.line_number - 1]
    return ComplianceCriterion(
        criterion=label,
        status=draft.status,
        rationale=draft.rationale.strip() or "See the quote.",
        evidence=[
            EvidenceItem.model_validate(
                {
                    "title": label,
                    "source_url": line.url,
                    "excerpt": line.text,
                    "source_confidence": 1.0,
                }
            )
        ],
    )


def check_audit(audit: SupplierAudit | None, evidence: Evidence) -> dict[str, ComplianceCriterion]:
    """Return the checked criteria. Pass `None` if there was nothing to audit."""
    return {
        name: _check_criterion(name, getattr(audit, name) if audit else None, evidence[name])
        for name in CRITERIA
    }


def overall_status(criteria: dict[str, ComplianceCriterion]) -> AuditStatus:
    """Return the worst status among the criteria."""
    statuses = {item.status for item in criteria.values()}
    for status in (AuditStatus.FAIL, AuditStatus.WARNING):
        if status in statuses:
            return status
    return AuditStatus.PASS


def verified_share(criteria: dict[str, ComplianceCriterion]) -> float:
    """Return the share of criteria backed by a quote."""
    return round(sum(bool(item.evidence) for item in criteria.values()) / len(criteria), 2)


def describe_findings(name: str, criteria: dict[str, ComplianceCriterion]) -> str:
    """Write the checked findings as plain text for the next agent."""
    lines = [f"Supplier: {name} (overall: {overall_status(criteria).value})"]
    for item in criteria.values():
        quote = f' Quote: "{item.evidence[0].excerpt}"' if item.evidence else ""
        lines.append(f"- {item.criterion}: {item.status.value}. {item.rationale}{quote}")
    return "\n".join(lines)


def summarize(
    material: str, checked: dict[str, dict[str, ComplianceCriterion]]
) -> tuple[str, str]:
    """Write the summary in German and English from the statuses, so it cannot contradict them."""
    german = {
        "carbon_footprint": "CO2-Fußabdruck",
        "human_rights_policy": "Menschenrechte",
        "iso_certifications": "ISO-Zertifikate",
    }
    english = {name: label for name, (label, _pattern) in CRITERIA.items()}

    def lines(labels: dict[str, str], headline: str) -> str:
        parts = [headline]
        for supplier, criteria in checked.items():
            statuses = ", ".join(
                f"{labels[name]} {item.status.value}" for name, item in criteria.items()
            )
            parts.append(f"{supplier}: {statuses}.")
        return " ".join(parts)

    count = len(checked)
    return (
        lines(german, f"{count} Lieferanten für {material} geprüft."),
        lines(english, f"{count} suppliers checked for {material}."),
    )
