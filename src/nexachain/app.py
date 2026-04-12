"""Streamlit dashboard for NexaChain audit execution."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

import streamlit as st
from pydantic import ValidationError

from nexachain.config.settings import AppSettings, get_settings
from nexachain.crew import get_telemetry_snapshot, run_audit
from nexachain.persistence import append_jsonl_record
from nexachain.schemas.compliance import ComplianceReport


def _emit(status_box: Any, message: str, show_raw: bool) -> None:
    """Emit execution traces with environment-aware visibility."""
    if show_raw:
        status_box.write(message)
        return

    safe_prefix = message.split(" - ", maxsplit=1)[0]
    status_box.write(safe_prefix)


def _normalize_report(result: Any) -> ComplianceReport | None:
    if isinstance(result, ComplianceReport):
        return result

    if isinstance(result, dict):
        try:
            return ComplianceReport.model_validate(result)
        except ValidationError:
            return None

    if isinstance(result, str):
        try:
            return ComplianceReport.model_validate_json(result)
        except ValidationError:
            return None

    return None


def _record_event(
    *,
    events: list[dict[str, str]],
    stage: str,
    message: str,
    severity: str,
) -> None:
    events.append({
        "time_utc": datetime.now(UTC).strftime("%H:%M:%S"),
        "stage": stage,
        "severity": severity,
        "message": message,
    })


def _display_events(
    events: list[dict[str, str]],
    *,
    show_raw_thoughts: bool,
) -> None:
    if not events:
        return

    if show_raw_thoughts:
        st.dataframe(events, use_container_width=True, hide_index=True)
        return

    sanitized: list[dict[str, str]] = []
    for event in events:
        sanitized.append({
            "time_utc": event["time_utc"],
            "stage": event["stage"],
            "severity": event["severity"],
            "message": event["stage"],
        })

    st.dataframe(sanitized, use_container_width=True, hide_index=True)


def _render_telemetry() -> None:
    telemetry = get_telemetry_snapshot()
    with st.expander("Runtime Telemetry", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Runs", telemetry["total_runs"])
        col2.metric("Cache Hit Rate", f"{telemetry['cache_hit_rate']:.0%}")
        col3.metric("Avg Duration", f"{telemetry['average_duration_ms']} ms")
        col4.metric("Fallback Runs", telemetry["fallback_runs"])

        st.json(telemetry)


def _persist_review_audit_event(
    *,
    settings: AppSettings,
    material: str,
    region: str,
    report: ComplianceReport,
    review_state: dict[str, str],
) -> tuple[str | None, str | None]:
    if not settings.persist_review_audit:
        return None, None

    report_payload = report.model_dump(mode="json")
    report_hash = hashlib.sha256(
        json.dumps(report_payload,
                   sort_keys=True).encode("utf-8")).hexdigest()

    payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "material": material,
        "region": region,
        "decision": review_state["decision"],
        "note": review_state["note"],
        "reviewed_at": review_state["reviewed_at"],
        "report_hash_sha256": report_hash,
        "supplier_count": len(report.suppliers),
    }

    try:
        resolved_path = append_jsonl_record(settings.review_audit_log_path,
                                            payload)
    except OSError as exc:
        return None, str(exc)

    return str(resolved_path), None


def _render_review_workflow(
    report: ComplianceReport,
    material: str,
    region: str,
    settings: AppSettings,
) -> None:
    st.subheader("Human Review")
    st.caption(
        "Approve, reject, and annotate the final recommendation before export."
    )

    review_key = f"review::{material.strip().lower()}::{region.strip().lower()}"
    note_key = f"{review_key}::note"
    review_log_key = f"{review_key}::log"

    if review_key not in st.session_state:
        st.session_state[review_key] = {
            "decision": "pending",
            "note": "",
            "reviewed_at": "",
        }
    if note_key not in st.session_state:
        st.session_state[note_key] = st.session_state[review_key]["note"]
    if review_log_key not in st.session_state:
        st.session_state[review_log_key] = ""

    st.text_area(
        "Reviewer Annotation",
        key=note_key,
        height=120,
        placeholder="Add approval rationale, risks, or follow-up actions.",
    )

    col_approve, col_reject = st.columns(2)
    if col_approve.button("Approve Final Recommendation", type="primary"):
        st.session_state[review_key] = {
            "decision": "approved",
            "note": st.session_state[note_key],
            "reviewed_at": datetime.now(UTC).isoformat(),
        }
        persisted_path, persist_error = _persist_review_audit_event(
            settings=settings,
            material=material,
            region=region,
            report=report,
            review_state=st.session_state[review_key],
        )
        if persist_error:
            st.error(f"Failed to persist review audit event: {persist_error}")
            st.session_state[review_log_key] = ""
        elif persisted_path:
            st.session_state[review_log_key] = persisted_path

    if col_reject.button("Reject Recommendation"):
        st.session_state[review_key] = {
            "decision": "rejected",
            "note": st.session_state[note_key],
            "reviewed_at": datetime.now(UTC).isoformat(),
        }
        persisted_path, persist_error = _persist_review_audit_event(
            settings=settings,
            material=material,
            region=region,
            report=report,
            review_state=st.session_state[review_key],
        )
        if persist_error:
            st.error(f"Failed to persist review audit event: {persist_error}")
            st.session_state[review_log_key] = ""
        elif persisted_path:
            st.session_state[review_log_key] = persisted_path

    review_state = st.session_state[review_key]
    decision = review_state["decision"]

    if decision == "approved":
        st.success("Review approved. Report export is enabled.")
        if st.session_state[review_log_key]:
            st.caption(
                f"Review audit trail persisted to {st.session_state[review_log_key]}"
            )
        export_payload = report.model_dump(mode="json")
        export_payload["review"] = review_state
        export_content = json.dumps(export_payload, indent=2)
        file_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        safe_material = "-".join(
            material.strip().lower().split()) or "material"
        safe_region = "-".join(region.strip().lower().split()) or "region"
        st.download_button(
            "Download Approved Report (JSON)",
            data=export_content,
            file_name=
            f"approved-audit-{safe_material}-{safe_region}-{file_stamp}.json",
            mime="application/json",
        )
        return

    if decision == "rejected":
        st.warning("Review rejected. Export remains blocked until approval.")
        if st.session_state[review_log_key]:
            st.caption(
                f"Review audit trail persisted to {st.session_state[review_log_key]}"
            )
        return

    st.info(
        "Review pending. Approve or reject the recommendation to finalize workflow."
    )


def main() -> None:
    """Render the Streamlit application."""
    settings = get_settings()

    st.set_page_config(page_title="NexaChain AI", page_icon="N", layout="wide")
    st.title("NexaChain AI - Agentic LkSG Auditor")
    st.caption(
        "Discover suppliers, audit LkSG signals, and generate bilingual recommendations."
    )
    _render_telemetry()

    material = st.text_input("Material", value="Green Steel")
    region = st.text_input("Region", value="Baden-Wuerttemberg")

    run_clicked = st.button("Run Audit", type="primary")
    if not run_clicked:
        previous_events = st.session_state.get("last_run_events", [])
        if previous_events:
            st.subheader("Last Run Events")
            _display_events(
                previous_events,
                show_raw_thoughts=settings.show_raw_thoughts,
            )
        return

    events: list[dict[str, str]] = []

    with st.status("Running multi-agent audit...") as status_box:
        _emit(status_box, "Phase 1 - Initializing crew",
              settings.show_raw_thoughts)
        _record_event(
            events=events,
            stage="phase_1",
            message="Initializing crew runtime",
            severity="info",
        )

        def on_audit_event(stage: str,
                           message: str,
                           severity: str = "info") -> None:
            _record_event(
                events=events,
                stage=stage,
                message=message,
                severity=severity,
            )
            _emit(status_box, f"{stage} - {message}",
                  settings.show_raw_thoughts)

        try:
            result = run_audit(
                material=material,
                region=region,
                event_handler=on_audit_event,
            )
        except Exception as exc:  # noqa: BLE001
            _record_event(
                events=events,
                stage="error",
                message=f"Audit execution failed: {exc}",
                severity="error",
            )
            status_box.update(label="Run failed", state="error")
            st.error(f"Audit execution failed: {exc}")
            st.session_state["last_run_events"] = events
            return

        _record_event(
            events=events,
            stage="phase_4",
            message="Building recommendation output",
            severity="info",
        )

        status_box.update(label="Run complete", state="complete")

    st.session_state["last_run_events"] = events

    report = _normalize_report(result)

    if report is None:
        st.warning(
            "Crew output was not compliant with ComplianceReport schema.")
        st.write(result)
        st.subheader("Execution Events")
        _display_events(events, show_raw_thoughts=settings.show_raw_thoughts)
        return

    st.success("Compliance report generated successfully.")
    st.metric("Supplier Pass Rate", f"{report.pass_rate:.0%}")

    st.subheader("Executive Summary (EN)")
    st.write(report.executive_summary_en)

    st.subheader("Executive Summary (DE)")
    st.write(report.executive_summary_de)

    st.subheader("Supplier Findings")
    st.json(report.model_dump(mode="json"))

    _render_review_workflow(
        report=report,
        material=material,
        region=region,
        settings=settings,
    )

    st.subheader("Execution Events")
    _display_events(events, show_raw_thoughts=settings.show_raw_thoughts)


if __name__ == "__main__":
    main()
