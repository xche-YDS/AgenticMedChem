#!/usr/bin/env python3
"""Standalone figure-compound extraction for papers already in the DB.

Runs only the figure extraction pass from MolAgent — no BioAgent,
SynAgent, or SAR table reprocessing. Inserts new compounds into the
existing DB with compound_id='fig-{name}' and source='figN'.

Usage:
    python -m extractor.run_figures [--db DB] [--work-dir WORK] --dir DIR
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

# Project root = the directory containing the `extractor` package.
DEFAULT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = DEFAULT_ROOT / "extractor" / "medchem.db"
DEFAULT_WORK = DEFAULT_ROOT / "extractor" / "work"

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def run_figure_extraction(
    pdf_dir: Path,
    db_path: Path,
    work_dir: Path,
) -> None:
    from .agents.mol_agent import extract_figure_compounds, find_figure_pages
    from .loader import load_paper
    from .store import sqlite_store as store

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    print(f"found {len(pdfs)} PDFs in {pdf_dir}")

    # Get existing paper IDs and SAR-table pages from DB
    con_check = sqlite3.connect(db_path)
    con_check.row_factory = sqlite3.Row
    paper_rows = con_check.execute("SELECT id, filename FROM papers").fetchall()
    paper_id_by_name = {r["filename"]: r["id"] for r in paper_rows}

    # Existing compound IDs per paper to avoid duplicates
    existing = set()
    for r in con_check.execute("SELECT paper_id, compound_id FROM compounds"):
        existing.add((r["paper_id"], r["compound_id"]))

    # SAR table pages per paper (to skip)
    sar_pages_by_paper: dict[int, set[int]] = {}
    for r in con_check.execute(
        "SELECT paper_id, page_num FROM scaffolds WHERE page_num IS NOT NULL"
    ):
        sar_pages_by_paper.setdefault(r["paper_id"], set()).add(r["page_num"])
    con_check.close()

    total_new = 0
    total_skipped = 0

    for pdf in pdfs:
        paper_id = paper_id_by_name.get(pdf.name)
        if paper_id is None:
            print(f"  SKIP {pdf.name} — not in DB (run extract-all first)")
            continue

        sar_pages = sar_pages_by_paper.get(paper_id, set())
        paper = load_paper(pdf, work_dir=work_dir / pdf.stem)
        fig_pages = find_figure_pages(paper)
        fig_pages = [p for p in fig_pages if p not in sar_pages]

        paper_new = 0
        paper_skip = 0
        for page_num in fig_pages:
            try:
                compounds = extract_figure_compounds(paper, page_num)
            except Exception as e:
                logger.error("%s p%d: figure extraction failed: %s", pdf.name, page_num, e)
                continue
            for c in compounds:
                cid = f"fig-{c['name']}"
                if (paper_id, cid) in existing:
                    paper_skip += 1
                    continue
                with store.connect(db_path) as con:
                    store.insert_compound(
                        con, paper_id, cid,
                        label_raw=c["name"],
                        canonical_smiles=c["smiles"],
                        scaffold_id=None,
                        r_groups={},
                        source=f"fig-p{page_num}",
                        page_num=page_num,
                        notes=c.get("role"),
                    )
                existing.add((paper_id, cid))
                paper_new += 1

        paper.close()
        total_new += paper_new
        total_skipped += paper_skip
        status = f"{paper_new} new" + (f", {paper_skip} dup" if paper_skip else "")
        print(f"  {pdf.name[:70]}  [{status}]")

    print(f"\ndone: {total_new} figure compounds added, {total_skipped} duplicates skipped")


def main() -> None:
    p = argparse.ArgumentParser(description="Figure-only compound extraction")
    p.add_argument("--db", default=str(DEFAULT_DB))
    p.add_argument("--work-dir", default=str(DEFAULT_WORK))
    p.add_argument("--dir", required=True, help="Directory with PDFs")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    setup_logging(args.log_level)
    run_figure_extraction(Path(args.dir), Path(args.db), Path(args.work_dir))


if __name__ == "__main__":
    main()
