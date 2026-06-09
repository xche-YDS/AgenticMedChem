"""Opus 4.7 vs 4.6 scaffold-extraction comparison.

Picks 6 diagnostic scaffolds that failed the Apr-4 audit (run dir
`040426-69-7/`) and re-runs MolAgent's focused scaffold read + Tier 0/2
audit on the exact same crops, this time with Opus 4.7.

Must be invoked with a fresh CLAUDE_CACHE_DIR so 4.6 cache hits don't
contaminate the 4.7 results (llm.py's cache key does not include model).

Usage:
    CLAUDE_MODEL=claude-opus-4-7 \
    CLAUDE_CACHE_DIR=extractor/llm_cache_opus47 \
    python -m extractor.tests.compare_opus47
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

AUDIT_DIR = Path(__file__).resolve().parents[2] / "extractor" / "040426-69-7"
AUDIT_JSON = AUDIT_DIR / "scaffold_audit.json"
REPORT_MD = AUDIT_DIR / "opus47_comparison.md"

# Default: all mismatched scaffolds. Override by setting PICKS to a
# specific list of scaffold_ids for a faster diagnostic run.
PICKS: list[int] | None = None  # None = every mismatch in scaffold_audit.json


def _load_cases() -> list[dict]:
    audit = json.loads(AUDIT_JSON.read_text())
    by_sid = {r["scaffold_id"]: r for r in audit}
    if PICKS is None:
        sids = [r["scaffold_id"] for r in audit if r.get("match") is False]
    else:
        sids = PICKS
    cases = []
    for sid in sids:
        r = by_sid[sid]
        img = Path(r["original_image"])
        if not img.exists():
            print(f"  !! sid={sid} image missing: {img}", file=sys.stderr)
            continue
        cases.append({
            "sid": sid,
            "paper": r["paper_filename"],
            "source": r["source"],
            "page": r["page_num"],
            "n_compounds": r["n_compounds"],
            "old_smiles": r["scaffold_smiles"],
            "old_diff_issues": r.get("diff_issues", []),
            "old_tier0_issues": r.get("tier0_issues", []),
            "image": img,
        })
    return cases


def _paper_stub(filename: str) -> str:
    """Compact stub for report tables (first 4 hyphen-separated words)."""
    return "-".join(filename.replace(".pdf", "").split("-")[:4])


def _summarize_issues(diff_issues: list[str], tier0_issues: list[str]) -> list[str]:
    """Compress audit issues to short tags so the report table is readable."""
    tags: list[str] = []
    txt = " | ".join(diff_issues + tier0_issues).lower()
    if "attachment point" in txt:
        tags.append("ATTACH")
    if "wedge-bond" in txt:
        tags.append("WEDGE")
    if "ring size mismatch" in txt:
        tags.append("RINGSIZE")
    if "substituent multiset" in txt:
        tags.append("SUBSET")
    if "substitution pattern" in txt:
        tags.append("PATTERN")
    if "no counterpart" in txt:
        tags.append("EXTRA")
    if "kekulize" in txt or "parse" in txt:
        tags.append("PARSE")
    return tags or ["other"]


def main() -> int:
    model = os.environ.get("CLAUDE_MODEL", "claude-opus-4-6")
    cache_dir = os.environ.get("CLAUDE_CACHE_DIR", "(default)")
    print(f"MODEL = {model}")
    print(f"CACHE = {cache_dir}")
    if model == "claude-opus-4-6":
        print("WARNING: CLAUDE_MODEL is 4-6 — this run won't test 4.7.", file=sys.stderr)

    # Deferred imports so env vars are read first
    from extractor.agents.mol_agent import _extract_scaffold_from_crop
    from extractor.audit_scaffolds import verify_scaffold

    cases = _load_cases()
    print(f"Loaded {len(cases)} cases")

    results: list[dict] = []
    for i, c in enumerate(cases, 1):
        sid = c["sid"]
        paper = _paper_stub(c["paper"])
        print(f"\n[{i}/{len(cases)}] sid={sid} {paper} ({c['source']} p{c['page']})")
        print(f"  old: {c['old_smiles'][:90]}")
        t0 = time.monotonic()
        name, new_smi, notes = _extract_scaffold_from_crop(c["image"])
        dt_extract = time.monotonic() - t0
        print(f"  new ({dt_extract:.1f}s): {new_smi[:90] or '(empty)'}")

        # Re-audit the new SMILES against the same crop
        new_audit: dict = {}
        new_match = None
        new_tags: list[str] = []
        if new_smi:
            t0 = time.monotonic()
            try:
                new_audit = verify_scaffold(new_smi, c["image"])
                new_match = new_audit.get("match")
                new_tags = _summarize_issues(
                    new_audit.get("diff_issues", []) or [],
                    new_audit.get("tier0_issues", []) or [],
                )
            except Exception as e:
                print(f"  !! verify_scaffold failed: {e}")
            dt_audit = time.monotonic() - t0
            print(f"  audit ({dt_audit:.1f}s): match={new_match} tags={new_tags}")

        results.append({
            **c,
            "new_smiles": new_smi,
            "new_notes": notes,
            "new_match": new_match,
            "new_diff_issues": new_audit.get("diff_issues", []) or [],
            "new_tier0_issues": new_audit.get("tier0_issues", []) or [],
            "new_tags": new_tags,
            "unchanged": new_smi == c["old_smiles"],
        })

    # ---- report ----
    lines: list[str] = []
    lines.append(f"# Opus 4.7 scaffold-extraction comparison")
    lines.append("")
    lines.append(f"- Model under test: `{model}`")
    lines.append(f"- Cache dir: `{cache_dir}`")
    lines.append(f"- Baseline: `040426-69-7/scaffold_audit.json` (Opus 4.6, Apr 4)")
    lines.append(f"- Cases: {len(results)}")
    lines.append("")

    # Summary table
    lines.append("## Summary")
    lines.append("")
    lines.append("| sid | paper | old tags | new tags | new match? | changed? | compounds |")
    lines.append("|---|---|---|---|---|---|---|")
    n_match = 0
    n_changed = 0
    for r in results:
        old_tags = _summarize_issues(r["old_diff_issues"], r["old_tier0_issues"])
        changed = "YES" if not r["unchanged"] else "no"
        if not r["unchanged"]:
            n_changed += 1
        if r["new_match"] is True:
            n_match += 1
        lines.append(
            f"| {r['sid']} | {_paper_stub(r['paper'])} | "
            f"{','.join(old_tags)} | {','.join(r['new_tags']) or '-'} | "
            f"**{r['new_match']}** | {changed} | {r['n_compounds']} |"
        )
    lines.append("")
    lines.append(f"- Matches ground-truth drawing: **{n_match}/{len(results)}**")
    lines.append(f"- SMILES changed from 4.6 output: **{n_changed}/{len(results)}**")
    lines.append("")

    # Per-case detail
    lines.append("## Per-case detail")
    lines.append("")
    for r in results:
        lines.append(f"### sid={r['sid']}  {r['paper']} / {r['source']}  (page {r['page']})")
        lines.append("")
        lines.append(f"- **image:** `{r['image']}`")
        lines.append(f"- **affects:** {r['n_compounds']} compounds")
        lines.append(f"- **old (4.6) SMILES:** `{r['old_smiles']}`")
        lines.append(f"- **new (4.7) SMILES:** `{r['new_smiles'] or '(empty)'}`")
        lines.append(f"- **old issues:** {r['old_diff_issues']}")
        lines.append(f"- **new issues:** {r['new_diff_issues'] or '(none — match!)' if r['new_match'] else r['new_diff_issues']}")
        if r["new_notes"]:
            lines.append(f"- **new model notes:** {r['new_notes']}")
        lines.append("")

    REPORT_MD.write_text("\n".join(lines))
    print(f"\nReport written to {REPORT_MD}")
    print(f"Match: {n_match}/{len(results)}  Changed: {n_changed}/{len(results)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
