"""Targeted scaffold repair.

For each scaffold that the audit flagged as mismatched, re-run the
vision extraction with a STRICTER prompt that includes:
  - the original scaffold prompt (ring counts, wedges, R-groups)
  - the CURRENT (wrong) SMILES that came out of Pass 1
  - the specific audit diff ("F-N distance is 3 in the drawing, 2 in
    your SMILES — fix it")

After each attempt, the audit is re-run. On match, accept and update
the DB. On mismatch, loop up to `max_retries` times. If all attempts
fail, leave the scaffold as-is and report "unrepaired".

Downstream effect of a successful repair:
  - scaffolds.scaffold_smiles is rewritten
  - every compound with that scaffold_id is re-assembled from the
    stored r_groups_json via molzip; compounds.canonical_smiles is
    updated. Compounds whose r-groups can't be parsed are left alone
    and logged.

Usage:

    python -m extractor.run repair-scaffolds <issue> [--dry-run]
        [--audit-json PATH] [--only-paper SUBSTR] [--max-retries 3]

The `--audit-json` defaults to `<issue_out>/scaffold_audit.json` — the
file emitted by `audit-scaffolds`. Running repair without a fresh
audit will re-use the last one.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from .audit_scaffolds import verify_scaffold
from .llm import call_vision

logger = logging.getLogger(__name__)


REPAIR_PROMPT = """You are looking at a scaffold drawing from a SAR
table in a medicinal chemistry paper. A previous extraction attempt
produced this SMILES:

    {prev_smi}

An automated audit compared the drawing to that SMILES and found
SPECIFIC mismatches. You MUST fix every one of them:

{diff_feedback}

General rules for reading the drawing (still apply):

(a) FIXED SUBSTITUENTS. Every halogen (F, Cl, Br), methyl, methoxy,
    CF3, oxo, etc. drawn on the scaffold goes into the scaffold
    SMILES — they are NOT R-groups.

(b) EXACT R-GROUP POSITIONS. Ortho/meta/para matters. Count atoms
    from the NH, the ring fusion, or another landmark to fix the
    attachment carbon. The audit's ring-distance numbers (1=ortho,
    2=meta, 3=para on a 6-ring) tell you exactly where substituents
    belong.

(c) WEDGE BONDS. If the audit flagged a wedge-signature mismatch,
    the drawing has a specific number of BOLD and DASHED wedges that
    your SMILES should reproduce. Count them in the image and encode
    them as @ / @@ stereocenters. A ring junction with BOTH wedges
    bold = cis (same face). One bold + one dashed = trans.

(d) ATTACHMENT POINTS ARE MANDATORY. Every R-group label (R1, R2,...)
    drawn on the scaffold MUST become [*:N] in the SMILES
    (R1→[*:1], R2→[*:2]).

In the `notes` field, first list every ring, its substituents with
positions, and every wedge bond you see. Then commit to the
corrected SMILES.

IMPORTANT: Return a FIXED SMILES — not the previous one unchanged. If
the audit said F is para to NH, put F para to NH. If it said 4 bold
wedges, draw 4 bold wedges in your SMILES.
"""

REPAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "scaffold_name": {"type": "string"},
        "scaffold_smiles_with_attachment_points": {"type": "string"},
        "notes": {"type": "string"},
    },
    "required": ["scaffold_smiles_with_attachment_points"],
}


@dataclass
class RepairResult:
    scaffold_id: int
    source: str
    paper_filename: str
    original_smi: str
    original_issues: list[str]
    attempts: list[dict] = field(default_factory=list)  # each: {smi, issues, match}
    final_smi: str | None = None
    repaired: bool = False
    n_compounds_rebuilt: int = 0
    n_compounds_failed: int = 0


def _format_diff_feedback(issues: list[str]) -> str:
    """Turn a list of audit diff issues into a numbered feedback block."""
    if not issues:
        return "(no specific issues reported — read the drawing more carefully)"
    return "\n".join(f"  {i+1}. {msg}" for i, msg in enumerate(issues))


def _reassemble_paper_compounds(
    con: sqlite3.Connection,
    scaffold_id: int,
    new_scaffold_smi: str,
    r_group_labels: list[str],
) -> tuple[int, int]:
    """Re-run molzip for every compound attached to this scaffold.

    Returns (n_rebuilt, n_failed). Compounds whose r_groups_json is
    missing or un-parseable are left untouched (they would have been
    broken before, too).
    """
    from .agents.mol_agent import assemble_smiles

    rows = con.execute(
        """SELECT id, compound_id, r_groups_json FROM compounds
           WHERE scaffold_id = ?""",
        (scaffold_id,),
    ).fetchall()

    n_ok = 0
    n_bad = 0
    for row in rows:
        cid = row[1]
        try:
            r_groups = json.loads(row[2]) if row[2] else {}
        except Exception:
            logger.warning("compound %s: r_groups_json unparseable", cid)
            n_bad += 1
            continue
        canonical = assemble_smiles(new_scaffold_smi, r_groups, r_group_labels)
        if canonical is None:
            logger.warning("compound %s: re-assembly returned None", cid)
            n_bad += 1
            continue
        con.execute(
            "UPDATE compounds SET canonical_smiles = ? WHERE id = ?",
            (canonical, row[0]),
        )
        n_ok += 1
    return n_ok, n_bad


def repair_one(
    audit_record: dict,
    db_path: Path,
    max_retries: int = 3,
    dry_run: bool = False,
) -> RepairResult:
    """Repair a single scaffold. `audit_record` is one element of
    scaffold_audit.json (must have scaffold_id, scaffold_smiles,
    original_image, diff_issues)."""
    sid = audit_record["scaffold_id"]
    image_path = audit_record.get("original_image")
    paper_filename = audit_record.get("paper_filename", "")
    source = audit_record.get("source", "")
    orig_smi = audit_record.get("scaffold_smiles", "")
    orig_issues = list(audit_record.get("diff_issues") or [])

    result = RepairResult(
        scaffold_id=sid, source=source, paper_filename=paper_filename,
        original_smi=orig_smi, original_issues=orig_issues,
    )

    if not image_path or not Path(image_path).exists():
        logger.warning("sid=%d: scaffold image not found — cannot repair", sid)
        return result
    if not orig_issues:
        logger.info("sid=%d: no diff issues reported — skipping", sid)
        return result

    current_smi = orig_smi
    current_issues = orig_issues

    for attempt in range(max_retries):
        prompt = REPAIR_PROMPT.format(
            prev_smi=current_smi or "(empty)",
            diff_feedback=_format_diff_feedback(current_issues),
        )
        try:
            raw = call_vision(prompt, [Path(image_path)], schema=REPAIR_SCHEMA)
        except Exception as e:
            logger.exception("sid=%d attempt %d: vision call failed", sid, attempt + 1)
            result.attempts.append({"smi": None, "issues": [f"vision error: {e}"],
                                     "match": False})
            break
        if not isinstance(raw, dict):
            result.attempts.append({"smi": None, "issues": ["non-dict result"],
                                     "match": False})
            continue

        new_smi = (raw.get("scaffold_smiles_with_attachment_points") or "").strip()
        if not new_smi:
            result.attempts.append({"smi": "", "issues": ["empty SMILES"],
                                     "match": False})
            continue

        # Audit the new SMILES
        v = verify_scaffold(new_smi, Path(image_path))
        is_match = bool(v.get("match"))
        diff = list(v.get("tier0_issues") or []) + list(v.get("diff_issues") or [])
        result.attempts.append({"smi": new_smi, "issues": diff, "match": is_match})
        logger.info(
            "sid=%d attempt %d: %s (%d issues)",
            sid, attempt + 1,
            "MATCH" if is_match else "still mismatch",
            len(diff),
        )
        if is_match:
            result.final_smi = new_smi
            result.repaired = True
            break
        # feed the fresh diff into the next retry
        current_smi = new_smi
        current_issues = diff

    # Apply to DB if we got a match and not dry-run
    if result.repaired and not dry_run:
        with sqlite3.connect(db_path) as con:
            r_labels_row = con.execute(
                "SELECT r_group_labels FROM scaffolds WHERE id=?", (sid,),
            ).fetchone()
            r_labels = json.loads(r_labels_row[0]) if r_labels_row and r_labels_row[0] else []
            con.execute(
                "UPDATE scaffolds SET scaffold_smiles = ? WHERE id = ?",
                (result.final_smi, sid),
            )
            n_ok, n_bad = _reassemble_paper_compounds(
                con, sid, result.final_smi, r_labels,
            )
            result.n_compounds_rebuilt = n_ok
            result.n_compounds_failed = n_bad
            # If every compound fails to re-assemble, the repaired SMILES is
            # structurally incompatible with the DB's r_groups_json (wrong R-
            # group count, missing [*:N] labels, etc.). Committing would leave
            # the scaffold row and its compounds inconsistent, so roll back
            # and mark the repair unsuccessful instead.
            if n_bad > 0 and n_ok == 0:
                con.rollback()
                result.repaired = False
                result.attempts[-1]["issues"].append(
                    f"rejected: all {n_bad} compounds failed re-assembly"
                )
                logger.warning(
                    "sid=%d: rolled back — repaired SMILES %r broke all %d compounds",
                    sid, result.final_smi, n_bad,
                )
                return result
            con.commit()
        logger.info(
            "sid=%d: updated DB — scaffold + %d compounds (%d failed)",
            sid, result.n_compounds_rebuilt, result.n_compounds_failed,
        )
    return result


def repair_all(
    audit_json_path: Path,
    db_path: Path,
    report_path: Path,
    only_paper: str | None = None,
    max_retries: int = 3,
    dry_run: bool = False,
) -> list[RepairResult]:
    """Repair every mismatched scaffold in `audit_json_path` and write a report."""
    audit = json.loads(audit_json_path.read_text())
    bad = [a for a in audit if a.get("match") is False and a.get("diff_issues")]
    if only_paper:
        bad = [a for a in bad if only_paper.lower() in (a.get("paper_filename", "").lower())]
    logger.info("repair: %d scaffolds to attempt (dry_run=%s)", len(bad), dry_run)

    results: list[RepairResult] = []
    for a in bad:
        try:
            r = repair_one(a, db_path, max_retries=max_retries, dry_run=dry_run)
        except Exception as e:
            logger.exception("repair failed for sid=%s", a.get("scaffold_id"))
            r = RepairResult(
                scaffold_id=a.get("scaffold_id", -1),
                source=a.get("source", ""),
                paper_filename=a.get("paper_filename", ""),
                original_smi=a.get("scaffold_smiles", ""),
                original_issues=list(a.get("diff_issues") or []),
            )
            r.attempts.append({"smi": None, "issues": [f"repair exception: {e}"],
                                "match": False})
        results.append(r)

    _write_repair_report(results, report_path, dry_run=dry_run)
    return results


def _write_repair_report(
    results: list[RepairResult], report_path: Path, dry_run: bool
) -> None:
    ok = [r for r in results if r.repaired]
    bad = [r for r in results if not r.repaired]

    lines: list[str] = []
    lines.append(f"# Scaffold repair report ({'dry run' if dry_run else 'applied'})\n")
    lines.append(f"- Attempted: **{len(results)}**")
    lines.append(f"- Repaired:  **{len(ok)}**")
    lines.append(f"- Failed:    **{len(bad)}**")
    rebuilt = sum(r.n_compounds_rebuilt for r in ok)
    failed = sum(r.n_compounds_failed for r in ok)
    if not dry_run:
        lines.append(f"- Compounds re-assembled: **{rebuilt}** ({failed} failed)")
    lines.append("")

    if ok:
        lines.append("## Repaired\n")
        for r in sorted(ok, key=lambda x: -x.n_compounds_rebuilt):
            stem = Path(r.paper_filename).stem
            lines.append(f"### sid={r.scaffold_id}  `{stem}` / {r.source}")
            lines.append(f"- **old SMILES:** `{r.original_smi}`")
            lines.append(f"- **new SMILES:** `{r.final_smi}`")
            lines.append(f"- **original diff:**")
            for i in r.original_issues:
                lines.append(f"  - {i}")
            if not dry_run:
                lines.append(f"- **compounds rebuilt:** {r.n_compounds_rebuilt} "
                             f"({r.n_compounds_failed} failed)")
            lines.append(f"- **attempts taken:** {len(r.attempts)}")
            lines.append("")
    if bad:
        lines.append("## Unrepaired\n")
        for r in sorted(bad, key=lambda x: x.scaffold_id):
            stem = Path(r.paper_filename).stem
            lines.append(f"### sid={r.scaffold_id}  `{stem}` / {r.source}")
            lines.append(f"- **SMILES:** `{r.original_smi}`")
            lines.append(f"- **original diff:**")
            for i in r.original_issues:
                lines.append(f"  - {i}")
            lines.append(f"- **attempts:** {len(r.attempts)}")
            for i, att in enumerate(r.attempts, 1):
                lines.append(f"  - **#{i}:** `{att.get('smi')}`")
                for iss in att.get("issues", [])[:3]:
                    lines.append(f"    - {iss}")
            lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")

    json_path = report_path.with_suffix(".json")
    json_path.write_text(json.dumps([
        {
            "scaffold_id": r.scaffold_id,
            "source": r.source,
            "paper_filename": r.paper_filename,
            "original_smi": r.original_smi,
            "final_smi": r.final_smi,
            "repaired": r.repaired,
            "original_issues": r.original_issues,
            "attempts": r.attempts,
            "n_compounds_rebuilt": r.n_compounds_rebuilt,
            "n_compounds_failed": r.n_compounds_failed,
        }
        for r in results
    ], indent=2), encoding="utf-8")
    logger.info("wrote repair report: %s (json %s)", report_path, json_path)
