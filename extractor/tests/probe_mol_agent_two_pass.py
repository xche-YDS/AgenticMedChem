"""End-to-end two-pass SAR table extraction on PIM/MNK page 5.

Expected output: all 15 rows (2a-2o) with R1/R2 SMILES + RDKit-assembled
canonical SMILES. Validates the per-row cropping strategy.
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

PIM_PAPER = Path(
    str(ROOT) + "/"
    "optimization-of-4-aniline-substituted-pyrido-3-2-d-pyrimidine-"
    "derivatives-as-pim-mnk-dual-inhibitors-with-antileukemia.pdf"
)
OUT = Path("/tmp/pim_mnk_two_pass.json")


def main() -> None:
    paper = load_paper(PIM_PAPER, work_dir=Path("/tmp/pim_mnk_work"))

    # Fully auto-located via TATR — no hard-coded bbox or row params.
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
        r1_show = smis[0][:35] if len(smis) > 0 else ""
        r2_show = smis[1][:35] if len(smis) > 1 else ""
        print(f"  {tag} {label:4s}  R1={r1_show:37s}  R2={r2_show}")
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
