#!/usr/bin/env python3
"""MedChem extractor CLI.

Usage:
    python -m extractor.run init-db
    python -m extractor.run extract <paper.pdf> [--db DB] [--work-dir WORK]
    python -m extractor.run extract-all [--dir PAPERS_DIR]
    python -m extractor.run extract-issue 040426-69-7
    python -m extractor.run extract-issue 032626-69-6
    python -m extractor.run status
    python -m extractor.run integrate     # cross-paper → MemPalace (TODO)
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Project root = the directory containing the `extractor` package.
DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = DEFAULT_ROOT / "extractor" / "medchem.db"
DEFAULT_WORK = DEFAULT_ROOT / "extractor" / "work"


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_init_db(args: argparse.Namespace) -> None:
    from .store import sqlite_store as store
    db = Path(args.db)
    store.init_db(db)
    print(f"initialized DB at {db}")


def cmd_extract(args: argparse.Namespace) -> None:
    from .pipeline import extract_paper
    from .store import sqlite_store as store

    db = Path(args.db)
    if not db.exists():
        store.init_db(db)

    pdf = Path(args.pdf).resolve()
    if not pdf.exists():
        print(f"not found: {pdf}", file=sys.stderr)
        sys.exit(1)

    result = extract_paper(pdf, db_path=db, work_dir=Path(args.work_dir))
    print(f"\n=== {result.filename} (paper_id={result.paper_id}) ===")
    print(f"  scaffolds:   {len(result.mol.scaffolds)}")
    print(f"  compounds:   {len(result.mol.compounds)}")
    print(f"  assays:      {len(result.bio.assays)}")
    print(f"  adme:        {len(result.bio.adme)}")
    print(f"  reactions:   {len(result.syn.reactions)}")
    print(f"  sar_notes:   {len(result.sar.sar_notes)}")
    print(f"  targets:     {len(result.target.targets)}")
    print(f"  review_flags:{len(result.review.flags)}")
    if result.errors:
        print(f"  errors:      {len(result.errors)}")
        for e in result.errors:
            print(f"    - {e}")


def cmd_extract_all(args: argparse.Namespace) -> None:
    from .pipeline import extract_paper
    from .store import sqlite_store as store

    db = Path(args.db)
    if not db.exists():
        store.init_db(db)

    papers_dir = Path(args.dir)
    pdfs = sorted(papers_dir.glob("*.pdf"))
    print(f"found {len(pdfs)} PDFs in {papers_dir}")
    for pdf in pdfs:
        print(f"\n--- {pdf.name}")
        try:
            result = extract_paper(pdf, db_path=db, work_dir=Path(args.work_dir))
            print(f"  ok: {len(result.mol.compounds)} compounds, "
                  f"{len(result.bio.assays)} assays, "
                  f"{len(result.bio.adme)} adme, "
                  f"{len(result.syn.reactions)} reactions, "
                  f"{len(result.sar.sar_notes)} sar_notes, "
                  f"{len(result.target.targets)} targets")
            if result.errors:
                print(f"  errors: {result.errors}")
        except Exception as e:
            print(f"  FAILED: {e}")


def cmd_extract_issue(args: argparse.Namespace) -> None:
    from .pipeline import extract_paper, load_result_json
    from .store import sqlite_store as store

    root = Path(args.root)
    issue = args.issue
    issue_pdf_dir = root / issue

    if not issue_pdf_dir.is_dir():
        print(f"issue folder not found: {issue_pdf_dir}", file=sys.stderr)
        sys.exit(1)

    # Per-issue output paths under extractor/<issue>/
    issue_out = root / "extractor" / issue
    db = issue_out / "medchem.db"
    work = issue_out / "work"
    results = issue_out / "results"

    if not db.exists():
        store.init_db(db)

    pdfs = sorted(issue_pdf_dir.glob("*.pdf"))
    print(f"found {len(pdfs)} PDFs in {issue_pdf_dir}")

    cached_count = 0
    extracted_count = 0
    failed_count = 0

    for pdf in pdfs:
        result_path = results / f"{pdf.stem}.json"
        cached = load_result_json(result_path)
        if cached is not None:
            n_cmpd = len(cached.get("mol", {}).get("compounds", []))
            n_assay = len(cached.get("bio", {}).get("assays", []))
            print(f"\n--- {pdf.name} [CACHED: {n_cmpd} compounds, {n_assay} assays]")
            cached_count += 1
            continue

        print(f"\n--- {pdf.name}")
        try:
            result = extract_paper(
                pdf, db_path=db, work_dir=work, result_dir=results,
            )
            print(f"  ok: {len(result.mol.compounds)} compounds, "
                  f"{len(result.bio.assays)} assays, "
                  f"{len(result.bio.adme)} adme, "
                  f"{len(result.syn.reactions)} reactions, "
                  f"{len(result.sar.sar_notes)} sar_notes, "
                  f"{len(result.target.targets)} targets")
            if result.errors:
                print(f"  errors: {result.errors}")
            extracted_count += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            failed_count += 1

    print(f"\n=== Done: {extracted_count} extracted, {cached_count} cached, {failed_count} failed ===")


def cmd_status(args: argparse.Namespace) -> None:
    import sqlite3
    db = Path(args.db)
    if not db.exists():
        print(f"no DB at {db}")
        return
    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT status, COUNT(*) as n FROM papers GROUP BY status"
        ).fetchall()
        total = con.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        print(f"papers: {total}")
        for r in rows:
            print(f"  {r['status']:10s} {r['n']}")
        for tbl in ("compounds", "assays", "adme_properties", "reactions", "joined_reactions", "sar_notes", "targets", "protac_components", "review_flags"):
            n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            print(f"  {tbl:14s} {n}")


def cmd_integrate(args: argparse.Namespace) -> None:
    from .agents.kintegration_agent import run_kintegration_agent
    n = run_kintegration_agent(Path(args.db), Path(args.mempalace_root))
    print(f"wrote {n} insights to MemPalace at {args.mempalace_root}")


def cmd_audit_scaffolds(args: argparse.Namespace) -> None:
    from .audit_scaffolds import audit_all_scaffolds

    root = Path(args.root)
    issue_out = root / "extractor" / args.issue
    db = Path(args.db) if args.db != str(DEFAULT_DB) else issue_out / "medchem.db"
    work = Path(args.work_dir) if args.work_dir != str(DEFAULT_WORK) else issue_out / "work"
    report = Path(args.report) if args.report else issue_out / "scaffold_audit.md"

    if not db.exists():
        print(f"no DB at {db}", file=sys.stderr)
        sys.exit(1)
    if not work.exists():
        print(f"no work dir at {work}", file=sys.stderr)
        sys.exit(1)

    audits = audit_all_scaffolds(
        db_path=db, work_root=work, report_path=report,
        only_paper=args.only_paper,
    )
    n_bad = sum(1 for a in audits if a.match is False)
    n_skip = sum(1 for a in audits if a.match is None)
    n_ok = sum(1 for a in audits if a.match is True)
    print(
        f"\n=== Audit done: {len(audits)} scaffolds — "
        f"{n_ok} match, {n_bad} mismatch, {n_skip} skipped ==="
    )
    print(f"report: {report}")


def cmd_repair_scaffolds(args: argparse.Namespace) -> None:
    from .repair_scaffolds import repair_all

    root = Path(args.root)
    issue_out = root / "extractor" / args.issue
    db = Path(args.db) if args.db != str(DEFAULT_DB) else issue_out / "medchem.db"
    audit_json = (
        Path(args.audit_json) if args.audit_json
        else issue_out / "scaffold_audit.json"
    )
    report = Path(args.report) if args.report else issue_out / "scaffold_repair.md"

    if not db.exists():
        print(f"no DB at {db}", file=sys.stderr)
        sys.exit(1)
    if not audit_json.exists():
        print(f"no audit JSON at {audit_json} — run audit-scaffolds first",
              file=sys.stderr)
        sys.exit(1)

    results = repair_all(
        audit_json_path=audit_json, db_path=db, report_path=report,
        only_paper=args.only_paper, max_retries=args.max_retries,
        dry_run=args.dry_run,
    )
    n_ok = sum(1 for r in results if r.repaired)
    n_bad = len(results) - n_ok
    n_cmpds = sum(r.n_compounds_rebuilt for r in results if r.repaired)
    mode = "DRY RUN" if args.dry_run else "APPLIED"
    print(
        f"\n=== Repair {mode}: {len(results)} attempted — "
        f"{n_ok} repaired, {n_bad} unrepaired ==="
    )
    if not args.dry_run:
        print(f"compounds re-assembled: {n_cmpds}")
    print(f"report: {report}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="extractor", description="MedChem extractor")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--db", default=str(DEFAULT_DB), help="SQLite DB path")
    p.add_argument("--work-dir", default=str(DEFAULT_WORK),
                   help="Work directory for rendered page PNGs")

    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="Create/upgrade the SQLite DB")

    sp = sub.add_parser("extract", help="Extract one paper")
    sp.add_argument("pdf", help="Path to PDF")

    sp = sub.add_parser("extract-all", help="Extract all PDFs in a directory")
    sp.add_argument("--dir", default=str(DEFAULT_ROOT))

    sp = sub.add_parser("extract-issue", help="Extract all PDFs for a journal issue")
    sp.add_argument("issue", help="Issue folder name (e.g. 040426-69-7)")
    sp.add_argument("--root", default=str(DEFAULT_ROOT))

    sub.add_parser("status", help="Print DB summary")

    sp = sub.add_parser("integrate", help="Run cross-paper KIntegrationAgent → MemPalace")
    sp.add_argument("--mempalace-root",
                    default=str(DEFAULT_ROOT / "extractor" / "mempalace"))

    sp = sub.add_parser(
        "audit-scaffolds",
        help="Compare each DB scaffold SMILES to its source drawing via vision LLM",
    )
    sp.add_argument("issue", help="Issue folder name (e.g. 040426-69-7)")
    sp.add_argument("--root", default=str(DEFAULT_ROOT))
    sp.add_argument("--only-paper", default=None,
                    help="Only audit scaffolds where paper filename contains this substring")
    sp.add_argument("--report", default=None,
                    help="Output .md path (default: extractor/<issue>/scaffold_audit.md)")

    sp = sub.add_parser(
        "repair-scaffolds",
        help="Re-extract audit-flagged scaffolds with a stricter prompt; "
             "update DB on match",
    )
    sp.add_argument("issue", help="Issue folder name (e.g. 040426-69-7)")
    sp.add_argument("--root", default=str(DEFAULT_ROOT))
    sp.add_argument("--audit-json", default=None,
                    help="Path to audit JSON (default: <issue_out>/scaffold_audit.json)")
    sp.add_argument("--only-paper", default=None,
                    help="Only repair scaffolds where paper filename contains this substring")
    sp.add_argument("--max-retries", type=int, default=3,
                    help="Max vision retries per scaffold (default 3)")
    sp.add_argument("--dry-run", action="store_true",
                    help="Don't write to DB — just report")
    sp.add_argument("--report", default=None,
                    help="Output .md path (default: extractor/<issue>/scaffold_repair.md)")

    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    dispatch = {
        "init-db": cmd_init_db,
        "extract": cmd_extract,
        "extract-all": cmd_extract_all,
        "extract-issue": cmd_extract_issue,
        "status": cmd_status,
        "integrate": cmd_integrate,
        "audit-scaffolds": cmd_audit_scaffolds,
        "repair-scaffolds": cmd_repair_scaffolds,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
