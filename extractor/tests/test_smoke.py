"""Smoke tests — verify the scaffold wires up without hitting the LLM.

Run: python -m pytest extractor/tests/test_smoke.py -v
or:  python extractor/tests/test_smoke.py
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from extractor.loader import load_paper  # noqa: E402
from extractor.store import sqlite_store as store  # noqa: E402

PIM_PAPER = Path(
    str(ROOT) + "/"
    "optimization-of-4-aniline-substituted-pyrido-3-2-d-pyrimidine-"
    "derivatives-as-pim-mnk-dual-inhibitors-with-antileukemia.pdf"
)


def test_schema_applies():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        store.init_db(db)
        with sqlite3.connect(db) as con:
            tables = {
                r[0] for r in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
        expected = {
            "papers", "scaffolds", "compounds", "assays",
            "reactions", "sar_notes", "review_flags",
        }
        missing = expected - tables
        assert not missing, f"missing tables: {missing}"
    print("OK: schema_applies")


def test_insert_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        store.init_db(db)
        with store.connect(db) as con:
            pid = store.upsert_paper(con, "foo.pdf", title="Foo", n_pages=10)
            sid = store.insert_scaffold(
                con, pid, source="t1",
                scaffold_name="pyrido[3,2-d]pyrimidine",
                scaffold_smiles="c1ncc2[*:2]cnc(N[*:1])c2n1",
                r_group_labels=["R1", "R2"],
                page_num=5,
            )
            cid = store.insert_compound(
                con, pid, compound_id="t1-2a", label_raw="2a",
                scaffold_id=sid, r_groups={"R1": "OC(C)C", "R2": "[H]"},
                page_num=5,
            )
            aid = store.insert_assay(
                con, pid, compound_id="t1-2a", compound_fk=cid,
                target="Mnk1", readout_type="%inhibition",
                value=75.0, unit="%", concentration="100 nM",
                page_num=5,
            )
            fid = store.insert_review_flag(
                con, pid, "compounds", "low", "missing",
                "test flag", row_id=cid,
            )
            nid = store.insert_sar_note(
                con, pid, "isopropoxy → cyclohexylmethoxy", "true",
                from_compound_id="t1-2a", to_compound_id="t1-2h",
                effect="Mnk1 IC50 230→45 nM",
            )

        with store.connect(db) as con:
            cmpds = store.fetch_compounds(con, pid)
            assays = store.fetch_assays(con, pid)
        assert len(cmpds) == 1
        assert cmpds[0]["compound_id"] == "t1-2a"
        assert json.loads(cmpds[0]["r_groups_json"]) == {"R1": "OC(C)C", "R2": "[H]"}
        assert len(assays) == 1 and assays[0]["target"] == "Mnk1"
    print("OK: insert_roundtrip")


def test_loader_opens_pim_paper():
    if not PIM_PAPER.exists():
        print(f"SKIP: loader_opens_pim_paper (missing {PIM_PAPER})")
        return
    with tempfile.TemporaryDirectory() as tmp:
        paper = load_paper(PIM_PAPER, work_dir=Path(tmp))
        try:
            assert paper.n_pages == 18, f"expected 18 pages, got {paper.n_pages}"
            t1 = paper.page_text(1)
            assert "pyrido" in t1.lower() or "pim" in t1.lower()
            # don't render in smoke test — keeps it fast
        finally:
            paper.close()
    print("OK: loader_opens_pim_paper")


def test_mol_agent_scans_pages():
    """Text-only scan for SAR table candidates — no LLM call."""
    if not PIM_PAPER.exists():
        print(f"SKIP: mol_agent_scans_pages (missing {PIM_PAPER})")
        return
    from extractor.agents.mol_agent import find_sar_table_pages
    with tempfile.TemporaryDirectory() as tmp:
        paper = load_paper(PIM_PAPER, work_dir=Path(tmp))
        try:
            pages = find_sar_table_pages(paper)
            assert len(pages) > 0, "expected at least one SAR table page"
            print(f"  (found {len(pages)} candidate pages: {pages})")
        finally:
            paper.close()
    print("OK: mol_agent_scans_pages")


if __name__ == "__main__":
    test_schema_applies()
    test_insert_roundtrip()
    test_loader_opens_pim_paper()
    test_mol_agent_scans_pages()
    print("\nall smoke tests passed.")
