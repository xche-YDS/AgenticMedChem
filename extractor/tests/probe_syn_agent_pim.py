"""One-shot probe: run SynAgent on the PIM/MNK paper.

This hits the LLM via call_vision for every candidate scheme page, so
expect several minutes of wall time depending on how many Scheme-N
pages the text heuristic turns up. Run manually after confirming no
other vision job is running.

Saves raw output to /tmp/pim_mnk_syn_probe.json and prints
ReactionRecords grouped by scheme.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from extractor.agents.syn_agent import run_syn_agent  # noqa: E402
from extractor.loader import load_paper  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
)

PIM_PAPER = Path(
    str(ROOT) + "/"
    "optimization-of-4-aniline-substituted-pyrido-3-2-d-pyrimidine-"
    "derivatives-as-pim-mnk-dual-inhibitors-with-antileukemia.pdf"
)
OUT = Path("/tmp/pim_mnk_syn_probe.json")


def main() -> None:
    assert PIM_PAPER.exists(), PIM_PAPER
    work = Path("/tmp/pim_mnk_work")
    work.mkdir(exist_ok=True)
    paper = load_paper(PIM_PAPER, work_dir=work)
    print(f"loaded {paper.filename} ({paper.n_pages} pages)")

    t0 = time.time()
    out = run_syn_agent(paper)
    dt = time.time() - t0
    print(f"\nSynAgent finished in {dt:.1f}s")
    print(f"total reaction records: {len(out.reactions)}")

    # Group by (scheme, level) for printing
    by_scheme: dict = {}
    for r in out.reactions:
        key = r.scheme or "<unknown>"
        by_scheme.setdefault(key, []).append(r)

    for scheme, records in by_scheme.items():
        print(f"\n=== {scheme} ===")
        level1 = [r for r in records if r.level == 1]
        level2 = [r for r in records if r.level == 2]

        print(f"-- Level 1 ({len(level1)} steps) --")
        for r in level1:
            print(f"  ({r.step_label}) p{r.page_num}")
            print(f"     reactant: {r.reactant_smiles}")
            print(f"     product : {r.product_smiles}")
            if r.notes:
                print(f"     notes   : {r.notes}")

        print(f"-- Level 2 ({len(level2)} steps) --")
        for r in level2:
            print(f"  ({r.step_label}) yield={r.yield_percent} "
                  f"solvent={r.solvent} temp={r.temperature} time={r.time_text}")
            print(f"     reagents: {r.reagents}")

    serialised = {
        "latency_s": dt,
        "reactions": [asdict(r) for r in out.reactions],
    }
    OUT.write_text(json.dumps(serialised, indent=2))
    print(f"\nsaved -> {OUT}")
    paper.close()


if __name__ == "__main__":
    main()
