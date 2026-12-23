"""CLI entrypoint for executing a NexaChain audit run."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from nexachain.crew import run_audit
from nexachain.schemas.compliance import ComplianceReport

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "output"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run NexaChain supplier audit")
    parser.add_argument("--material",
                        required=True,
                        help="Material to source, e.g. Green Steel")
    parser.add_argument("--region",
                        required=True,
                        help="German region, e.g. Baden-Wuerttemberg")
    parser.add_argument(
        "--output-file",
        default="",
        help="Optional custom output file path",
    )
    return parser.parse_args()


def _to_serializable_payload(result: Any) -> dict[str, Any]:
    if isinstance(result, ComplianceReport):
        return result.model_dump(mode="json")

    if isinstance(result, BaseModel):
        return result.model_dump(mode="json")

    if isinstance(result, dict):
        return result

    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except json.JSONDecodeError:
            return {"raw_result": result}
        if isinstance(parsed, dict):
            return parsed
        return {"raw_result": parsed}

    return {"raw_result": str(result)}


def main() -> int:
    """Execute a crew run and persist results."""
    args = parse_args()
    result = run_audit(
        material=args.material,
        region=args.region,
        event_handler=lambda stage, message, _severity: print(f"[{stage}] {message}", flush=True),
    )
    payload = _to_serializable_payload(result)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.output_file:
        output_path = Path(args.output_file)
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        safe_material = "-".join(args.material.lower().split())
        output_path = OUTPUT_DIR / f"audit-{safe_material}-{stamp}.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    print(f"Saved audit output to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
