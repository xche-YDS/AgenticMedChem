"""One-shot probe: run BioAgent on the PIM/MNK paper.

This hits the LLM once per TATR-detected activity table on each candidate
page. Expect a few vision calls (one per table) in total. Unlike the SAR
extraction, assay tables are transcribed in a single pass because the
cells are plain text.

Saves raw output + parsed records to /tmp/pim_mnk_bio_probe.json.

DO NOT run this alongside another vision-heavy probe — the CLI runs
sequentially and you'll double-book the LLM.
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

from extractor.agents.bio_agent import run_bio_agent  # noqa: E402
from extractor.loader import load_paper  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

PIM_PAPER = Path(
    str(ROOT) + "/"
    "optimization-of-4-aniline-substituted-pyrido-3-2-d-pyrimidine-"
    "derivatives-as-pim-mnk-dual-inhibitors-with-antileukemia.pdf"
)
OUT = Path("/tmp/pim_mnk_bio_probe.json")


def _fmt(rec) -> str:
    val = rec.value
    if val is None:
        val_s = "null"
    elif isinstance(val, float):
        val_s = f"{val:g}"
    else:
        val_s = str(val)
    cond = f" ({rec.conditions})" if rec.conditions else ""
    return (
        f"  {rec.compound_id:<10s} "
        f"target={rec.target or '?':<14s} "
        f"readout={rec.readout_type or '?':<12s} "
        f"val={val_s:>10s} {rec.unit or '':<6s}"
        f" p{rec.page_num}{cond}"
    )


def main() -> None:
    assert PIM_PAPER.exists(), PIM_PAPER
    work = Path("/tmp/pim_mnk_work")
    work.mkdir(exist_ok=True)
    paper = load_paper(PIM_PAPER, work_dir=work)
    print(f"loaded {paper.filename} ({paper.n_pages} pages)")

    t0 = time.time()
    out = run_bio_agent(paper)
    dt = time.time() - t0

    print(f"\nBioAgent took {dt:.1f}s")
    print(f"total AssayRecords: {len(out.assays)}")

    print("\n--- first 10 records ---")
    for rec in out.assays[:10]:
        print(_fmt(rec))

    # Aggregate stats
    by_page: dict[int, int] = {}
    by_target: dict[str, int] = {}
    by_readout: dict[str, int] = {}
    for r in out.assays:
        by_page[r.page_num or 0] = by_page.get(r.page_num or 0, 0) + 1
        by_target[r.target or "?"] = by_target.get(r.target or "?", 0) + 1
        by_readout[r.readout_type or "?"] = by_readout.get(r.readout_type or "?", 0) + 1

    print("\n--- by page ---")
    for k in sorted(by_page):
        print(f"  p{k}: {by_page[k]}")
    print("\n--- by target ---")
    for k, v in sorted(by_target.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {v}")
    print("\n--- by readout_type ---")
    for k, v in sorted(by_readout.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {v}")

    payload = {
        "latency_s": dt,
        "n_records": len(out.assays),
        "by_page": by_page,
        "by_target": by_target,
        "by_readout": by_readout,
        "records": [asdict(r) for r in out.assays],
    }
    OUT.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nsaved -> {OUT}")
    paper.close()


if __name__ == "__main__":
    main()
