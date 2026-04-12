"""Persistence helpers for telemetry and review audit events."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_output_path(path_value: str) -> Path:
    """Resolve an output path from absolute or project-relative input."""
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


def append_jsonl_record(path_value: str, payload: Mapping[str, Any]) -> Path:
    """Append one JSON object record to a JSONL file and return the resolved path."""
    resolved_path = resolve_output_path(path_value)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    with resolved_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(payload), ensure_ascii=True))
        handle.write("\n")

    return resolved_path
