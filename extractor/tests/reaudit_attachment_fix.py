"""Re-audit after the attachment-point diff fix.

Applies the patched `diff_facts` to:
  (A) the 4.6 baseline scaffolds in 040426-69-7/scaffold_audit.json
  (B) the 4.7 repair dry-run final SMILES in scaffold_repair_dry_opus47.json

Produces a short report of how many previously-flagged mismatches
were false positives caused by the non-numeric attachment-label bug.

Run with:
    CLAUDE_MODEL=claude-opus-4-7 \
    CLAUDE_CACHE_DIR=extractor/llm_cache_opus47 \
    python3 -u -m extractor.tests.reaudit_attachment_fix
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

AUDIT_DIR = Path(__file__).resolve().parents[2] / "extractor" / "040426-69-7"
BASELINE = AUDIT_DIR / "scaffold_audit.json"
DRY_RUN = AUDIT_DIR / "scaffold_repair_dry_opus47.json"
REPORT = AUDIT_DIR / "reaudit_attachment_fix.md"


def _audit_one(smi: str, image: Path, verify) -> tuple[bool | None, list[str]]:
    if not smi:
        return None, ["(empty SMILES)"]
    try:
        res = verify(smi, image)
    except Exception as e:
        return None, [f"verify error: {e}"]
    return res.get("match"), res.get("diff_issues") or []


def main() -> int:
    model = os.environ.get("CLAUDE_MODEL", "?")
    cache = os.environ.get("CLAUDE_CACHE_DIR", "(default)")
    print(f"MODEL = {model}")
    print(f"CACHE = {cache}")

    from extractor.audit_scaffolds import verify_scaffold

    # ---- (A) re-audit the 4.6 baseline ----
    baseline = json.loads(BASELINE.read_text())
    a_records = []
    print(f"\n=== (A) Re-auditing 4.6 baseline ({len(baseline)} scaffolds) ===")
    for i, r in enumerate(baseline, 1):
        sid = r["scaffold_id"]
        smi = r["scaffold_smiles"]
        img = Path(r["original_image"])
        if not img.exists():
            print(f"  sid={sid} image missing")
            continue
        t0 = time.monotonic()
        match, issues = _audit_one(smi, img, verify_scaffold)
        dt = time.monotonic() - t0
        was_match = r.get("match")
        change = ""
        if was_match != match:
            change = f" CHANGED ({was_match} -> {match})"
        print(
            f"  [{i}/{len(baseline)}] sid={sid}  {dt:4.1f}s  "
            f"match={match}  issues={len(issues)}{change}"
        )
        a_records.append({
            "sid": sid,
            "paper": r["paper_filename"],
            "source": r["source"],
            "old_match": was_match,
            "new_match": match,
            "old_issues": r.get("diff_issues", []),
            "new_issues": issues,
        })

    # ---- (B) re-audit the 4.7 dry-run — every attempted SMILES ----
    # For each scaffold, audit every attempt's SMILES under the patched diff
    # and take the best outcome (match if any attempt matched, else fewest
    # issues). `final_smi` is None for unrepaired scaffolds, so we cannot
    # rely on it.
    dry = json.loads(DRY_RUN.read_text())
    b_records = []
    print(f"\n=== (B) Re-auditing 4.7 dry-run output ({len(dry)} scaffolds) ===")
    img_by_sid = {r["scaffold_id"]: Path(r["original_image"]) for r in baseline}
    for i, r in enumerate(dry, 1):
        sid = r["scaffold_id"]
        img = img_by_sid.get(sid)
        if img is None or not img.exists():
            print(f"  sid={sid} image missing")
            continue
        best_match: bool | None = None
        best_issues: list[str] = []
        best_smi = ""
        best_attempt_idx = -1
        for ai, att in enumerate(r.get("attempts", []), 1):
            smi = att.get("smi") or ""
            if not smi:
                continue
            t0 = time.monotonic()
            m, iss = _audit_one(smi, img, verify_scaffold)
            dt = time.monotonic() - t0
            # Prefer a match; otherwise keep the attempt with fewest issues
            if m is True:
                best_match, best_issues, best_smi, best_attempt_idx = m, iss, smi, ai
                break
            if best_attempt_idx == -1 or len(iss) < len(best_issues):
                best_match, best_issues, best_smi, best_attempt_idx = m, iss, smi, ai
        was_repaired = r.get("repaired", False)
        change = ""
        if was_repaired != (best_match is True):
            change = f" CHANGED (repaired={was_repaired} -> match={best_match})"
        print(
            f"  [{i}/{len(dry)}] sid={sid}  "
            f"match={best_match}  issues={len(best_issues)}  "
            f"via attempt #{best_attempt_idx}{change}"
        )
        b_records.append({
            "sid": sid,
            "paper": r["paper_filename"],
            "source": r["source"],
            "old_repaired": was_repaired,
            "new_match": best_match,
            "new_smi": best_smi,
            "best_attempt": best_attempt_idx,
            "old_issues": r["attempts"][-1]["issues"] if r.get("attempts") else [],
            "new_issues": best_issues,
        })

    # ---- report ----
    a_matched_before = sum(1 for r in a_records if r["old_match"] is True)
    a_matched_after = sum(1 for r in a_records if r["new_match"] is True)
    b_matched_before = sum(1 for r in b_records if r["old_repaired"])
    b_matched_after = sum(1 for r in b_records if r["new_match"] is True)

    lines: list[str] = []
    lines.append("# Re-audit after attachment-point diff fix")
    lines.append("")
    lines.append(f"- Model: `{model}`  (vision calls replayed from cache)")
    lines.append(f"- Fix: `audit_scaffolds.py::diff_facts` — non-numeric vision "
                 "labels (R, X, A, linker) now counted instead of silently dropped.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Corpus | Before fix | After fix | Delta |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| 4.6 baseline (DB)  | {a_matched_before}/{len(a_records)} | "
        f"{a_matched_after}/{len(a_records)} | "
        f"{a_matched_after - a_matched_before:+d} |"
    )
    lines.append(
        f"| 4.7 dry-run repair | {b_matched_before}/{len(b_records)} | "
        f"{b_matched_after}/{len(b_records)} | "
        f"{b_matched_after - b_matched_before:+d} |"
    )
    lines.append("")

    lines.append("## 4.6 baseline — mismatch → match (false positives cleared)")
    lines.append("")
    for r in a_records:
        if r["old_match"] is False and r["new_match"] is True:
            lines.append(f"- sid={r['sid']} ({r['source']}, {r['paper'][:50]})")
    lines.append("")

    lines.append("## 4.7 dry-run — unrepaired → match (false positives cleared)")
    lines.append("")
    for r in b_records:
        if not r["old_repaired"] and r["new_match"] is True:
            lines.append(f"- sid={r['sid']} ({r['source']}, {r['paper'][:50]})")
    lines.append("")

    lines.append("## 4.7 dry-run — still unrepaired after fix")
    lines.append("")
    for r in b_records:
        if r["new_match"] is not True:
            lines.append(
                f"- sid={r['sid']} ({r['source']}) — "
                f"{len(r['new_issues'])} issues: "
                f"{r['new_issues'][:2]}"
            )
    lines.append("")

    REPORT.write_text("\n".join(lines))
    print(f"\nReport: {REPORT}")
    print(f"4.6 baseline: {a_matched_before} -> {a_matched_after}  "
          f"({a_matched_after - a_matched_before:+d})")
    print(f"4.7 dry-run:  {b_matched_before} -> {b_matched_after}  "
          f"({b_matched_after - b_matched_before:+d})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
