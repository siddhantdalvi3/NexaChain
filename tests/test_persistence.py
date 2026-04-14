"""Tests for persistence utilities."""

from __future__ import annotations

import json
from pathlib import Path

from nexachain.persistence import append_jsonl_record, resolve_output_path


def test_resolve_output_path_keeps_absolute_path(tmp_path: Path) -> None:
    absolute = tmp_path / "telemetry.jsonl"
    resolved = resolve_output_path(str(absolute))
    assert resolved == absolute


def test_append_jsonl_record_writes_line(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "review.jsonl"
    payload = {"decision": "approved", "material": "Green Steel"}

    resolved = append_jsonl_record(str(target), payload)

    assert resolved == target
    assert target.exists()
    lines = target.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    stored = json.loads(lines[0])
    assert stored["decision"] == "approved"
    assert stored["material"] == "Green Steel"
