"""One-shot probe: run MolAgent's SAR-table extraction on PIM/MNK page 5.

This actually hits the LLM (~4 min at 400 DPI per the DPI table). Run it
once to validate the end-to-end MolAgent flow on real data, then use the
saved output in future unit tests.

Saves raw + assembled output to /tmp/pim_mnk_mol_probe.json.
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
    assemble_smiles,
    extract_sar_table,
)
from extractor.loader import load_paper  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

PIM_PAPER = Path(
    str(ROOT) + "/"
    "optimization-of-4-aniline-substituted-pyrido-3-2-d-pyrimidine-"
    "derivatives-as-pim-mnk-dual-inhibitors-with-antileukemia.pdf"
)
OUT = Path("/tmp/pim_mnk_mol_probe.json")


def main() -> None:
    assert PIM_PAPER.exists(), PIM_PAPER
    work = Path("/tmp/pim_mnk_work")
    work.mkdir(exist_ok=True)
    paper = load_paper(PIM_PAPER, work_dir=work)
    print(f"loaded {paper.filename} ({paper.n_pages} pages)")

    t0 = time.time()
    raw = extract_sar_table(paper, page_num=5, dpi=400)
    dt = time.time() - t0
    print(f"\nvision call took {dt:.1f}s")
    print(f"is_sar_table: {raw.get('is_sar_table')}")
    print(f"scaffold_name: {raw.get('scaffold_name')}")
    print(f"scaffold_smiles: {raw.get('scaffold_smiles_with_attachment_points')}")
    print(f"r_group_columns: {raw.get('r_group_columns')}")
    print(f"rows: {len(raw.get('rows', []))}")

    scaffold_smi = raw.get("scaffold_smiles_with_attachment_points") or ""
    cols = raw.get("r_group_columns") or []
    print("\n--- per-row assembly ---")
    results = []
    for row in raw.get("rows", []):
        label = row.get("label", "")
        smis = row.get("r_group_smiles", [])
        r_groups = dict(zip(cols, smis))
        canonical = assemble_smiles(scaffold_smi, r_groups, cols)
        print(f"  {label:6s}  {canonical}")
        if not canonical:
            print(f"          r_groups={r_groups}")
        results.append({"label": label, "r_groups": r_groups, "canonical": canonical})

    OUT.write_text(json.dumps({"raw": raw, "assembled": results, "latency_s": dt}, indent=2))
    print(f"\nsaved → {OUT}")
    paper.close()


if __name__ == "__main__":
    main()
