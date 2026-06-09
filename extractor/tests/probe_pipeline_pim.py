"""End-to-end pipeline probe on PIM/MNK paper.

Runs the full `extract_paper()` flow:
  - load paper
  - Mol/Bio/Syn in parallel (Bio/Syn are currently stubs → empty outputs)
  - SAR (stub), Reviewer (stub)
  - SQLite persist

This exercises run_mol_agent through the real pipeline.py orchestration,
not the inner extract_sar_table_two_pass path directly. Confirms the
multi-page loop, error handling, and persistence all work.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from extractor.pipeline import extract_paper  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

PIM_PAPER = Path(
    str(ROOT) + "/"
    "optimization-of-4-aniline-substituted-pyrido-3-2-d-pyrimidine-"
    "derivatives-as-pim-mnk-dual-inhibitors-with-antileukemia.pdf"
)
DB = Path("/tmp/pim_mnk_pipeline.db")
WORK = Path("/tmp/pim_mnk_pipeline_work")


def main() -> None:
    if DB.exists():
        DB.unlink()

    t0 = time.time()
    result = extract_paper(PIM_PAPER, db_path=DB, work_dir=WORK)
    dt = time.time() - t0

    print(f"\npipeline wall time: {dt:.1f}s")
    print(f"paper_id:           {result.paper_id}")
    print(f"filename:           {result.filename}")
    print(f"scaffolds:          {len(result.mol.scaffolds)}")
    print(f"compounds:          {len(result.mol.compounds)}")
    print(f"assays (stub):      {len(result.bio.assays)}")
    print(f"reactions (stub):   {len(result.syn.reactions)}")
    print(f"sar notes (stub):   {len(result.sar.sar_notes)}")
    print(f"review flags:       {len(result.review.flags)}")
    print(f"errors:             {result.errors}")

    print("\nscaffolds:")
    for s in result.mol.scaffolds:
        print(f"  {s.source} p{s.page_num}: {s.scaffold_smiles}")

    print("\ncompounds (first 20):")
    for c in result.mol.compounds[:20]:
        ok = "OK  " if c.canonical_smiles and "[*" not in c.canonical_smiles else "FAIL"
        print(f"  {ok} {c.compound_id:12s}  {c.canonical_smiles}")
    if len(result.mol.compounds) > 20:
        print(f"  ... +{len(result.mol.compounds) - 20} more")

    n_ok = sum(
        1 for c in result.mol.compounds
        if c.canonical_smiles and "[*" not in c.canonical_smiles
    )
    print(f"\n{n_ok}/{len(result.mol.compounds)} compounds assembled successfully")
    print(f"db: {DB}")


if __name__ == "__main__":
    main()
