"""Generality test: run the TATR-driven two-pass extractor on a SECOND
paper with no per-paper tuning.

Target: NUAK1 inhibitors paper, page 5 (TATR reports a clean table
detection @ score=1.000 with 9 data rows, 8 columns).

The point of this probe is to confirm the pipeline works out-of-the-box
on an unseen paper — same `TableLocation(page_num=N, dpi=600)` spec, no
bbox or row tuning.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from extractor.agents.mol_agent import (  # noqa: E402
    TableLocation,
    assemble_smiles,
    extract_sar_table_two_pass,
)
from extractor.loader import load_paper  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

NUAK1_PAPER = Path(
    str(ROOT) + "/"
    "structure-based-design-of-potent-and-highly-selective-nuak1-"
    "inhibitors-by-exploiting-a-unique-glutamate-switch-for-the.pdf"
)
OUT = Path("/tmp/nuak1_two_pass.json")


def main() -> None:
    paper = load_paper(NUAK1_PAPER, work_dir=Path("/tmp/nuak1_work"))
    location = TableLocation(page_num=5, dpi=600)

    t0 = time.time()
    result = extract_sar_table_two_pass(paper, location, max_workers=4)
    dt = time.time() - t0
    print(f"\ntotal wall time: {dt:.1f}s")

    scaffold = result.get("scaffold_smiles_with_attachment_points", "")
    cols = result.get("r_group_columns", [])
    print(f"scaffold:        {scaffold}")
    print(f"columns:         {cols}")
    print(f"rows:            {len(result.get('rows', []))}")
    print()

    n_ok = 0
    assembled = []
    for row in result.get("rows", []):
        label = row.get("label", "?")
        smis = row.get("r_group_smiles", [])
        r_groups = dict(zip(cols, smis))
        canonical = assemble_smiles(scaffold, r_groups, cols)
        ok = bool(canonical) and "[*" not in canonical
        if ok:
            n_ok += 1
        tag = "OK  " if ok else "FAIL"
        shown = "  ".join(f"{c}={(s or '')[:30]}" for c, s in zip(cols, smis))
        print(f"  {tag} {label:6s}  {shown}")
        if canonical:
            print(f"            → {canonical}")
        assembled.append(
            {"label": label, "r_groups": r_groups, "canonical": canonical}
        )

    print(f"\n{n_ok}/{len(result.get('rows', []))} rows assembled successfully")
    OUT.write_text(
        json.dumps(
            {"raw": result, "assembled": assembled, "latency_s": dt}, indent=2,
        )
    )
    print(f"saved → {OUT}")
    paper.close()


if __name__ == "__main__":
    main()
