"""Retry a specific set of scaffold_ids through repair_one.

Used when a batch repair-scaffolds run hit a transient CLI outage on the
tail scaffolds and we don't want to re-process the 24 that already
succeeded. Writes to DB the same way repair_all would.

Usage:
    SIDS=31,33,34,36 \
    CLAUDE_MODEL=claude-opus-4-7 \
    CLAUDE_CACHE_DIR=extractor/llm_cache_opus47 \
    python3 -u -m extractor.tests.retry_sids
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

AUDIT_DIR = Path(__file__).resolve().parents[2] / "extractor" / "040426-69-7"
AUDIT_JSON = AUDIT_DIR / "scaffold_audit.json"
DB = AUDIT_DIR / "medchem.db"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def main() -> int:
    sids_env = os.environ.get("SIDS", "")
    if not sids_env:
        print("SIDS env var required (comma-separated)", file=sys.stderr)
        return 2
    sids = {int(s) for s in sids_env.split(",") if s.strip()}
    print(f"Targeting sids: {sorted(sids)}")

    from extractor.repair_scaffolds import repair_one

    audit = json.loads(AUDIT_JSON.read_text())
    records = [a for a in audit if a.get("scaffold_id") in sids]
    print(f"Loaded {len(records)} audit records\n")

    results = []
    for a in records:
        sid = a["scaffold_id"]
        print(f"--- sid={sid} ---")
        try:
            r = repair_one(a, DB, max_retries=3, dry_run=False)
            print(
                f"  final: repaired={r.repaired}  "
                f"attempts={len(r.attempts)}  "
                f"rebuilt={r.n_compounds_rebuilt}"
            )
            results.append(r)
        except Exception as e:
            print(f"  EXCEPTION: {e}")
    ok = sum(1 for r in results if r.repaired)
    print(f"\n=== Retry: {len(results)} attempted — {ok} repaired, {len(results)-ok} unrepaired ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
