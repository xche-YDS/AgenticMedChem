"""Smoke tests for the patent extraction pipeline.

The full end-to-end test requires:
  - EPO_OPS_KEY / EPO_OPS_SECRET in env
  - Claude Code CLI available + Max plan
  - Network access

It is marked `integration` so unit-level imports / parsing tests can still
run in plain CI.

Run only the unit tests:
    python -m pytest extractor/tests/test_patent_smoke.py -k 'not integration'

Run everything (including LLM calls):
    EPO_OPS_KEY=... EPO_OPS_SECRET=... python -m pytest \
        extractor/tests/test_patent_smoke.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

# ---- Unit / import smoke ----

def test_imports():
    from extractor.patents import fetcher, loader, pipeline, run, sections  # noqa: F401
    from extractor.agents import glue_agent, markush_genus_agent  # noqa: F401
    from extractor.store import patents_store  # noqa: F401
    from extractor.agents.base import (
        GlueAgentOutput, GlueComponentRecord,
        MarkushGenusOutput, MarkushGenusRecord,
    )
    # Smoke construct
    GlueAgentOutput()
    MarkushGenusOutput()


def test_parse_number():
    from extractor.patents.fetcher import parse_number
    pn = parse_number("WO2024123456A1")
    assert pn.country == "WO"
    assert pn.number == "2024123456"
    assert pn.kind == "A1"
    assert pn.epodoc == "WO2024123456"

    pn2 = parse_number("US 11,123,456 B2")
    assert pn2.country == "US"
    assert pn2.number == "11123456"
    assert pn2.kind == "B2"

    with pytest.raises(ValueError):
        parse_number("not a patent")


def test_section_finder():
    from extractor.patents.sections import find_sections
    pages = [
        (1, "FIELD OF THE INVENTION\nThis invention relates to..."),
        (2, "BACKGROUND OF THE INVENTION\nProtein degradation..."),
        (3, "SUMMARY OF THE INVENTION\nThe invention provides..."),
        (4, "DETAILED DESCRIPTION\nVarious embodiments..."),
        (10, "EXAMPLES\nExample 1\nA mixture of..."),
        (11, "Example 2\nA mixture of..."),
        (50, "Biological Activity\nCompounds were tested..."),
        (52, "Table 1\nCompound  IC50 (nM)\n..."),
        (60, "What is claimed is:\n1. A compound of formula (I)..."),
    ]
    idx = find_sections(pages, n_pages=80)
    assert "EXAMPLES" in idx.sections
    assert "BIOLOGY" in idx.sections
    assert "CLAIMS" in idx.sections
    assert idx.sections["EXAMPLES"][0] == 10
    # Table 1 mentioned on page 52
    assert 52 in idx.table_pages[1]


def test_init_patents_db(tmp_path):
    from extractor.store import patents_store
    db = tmp_path / "patents.db"
    patents_store.init_patents_db(db)
    assert db.exists()
    # Verify the new tables exist
    import sqlite3
    with sqlite3.connect(db) as con:
        rows = con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name IN ('markush_definitions','glue_components','papers','compounds','assays')"
        ).fetchall()
    names = {r[0] for r in rows}
    assert names == {
        "markush_definitions", "glue_components",
        "papers", "compounds", "assays",
    }


def test_upsert_patent_roundtrip(tmp_path):
    from extractor.store import patents_store
    db = tmp_path / "patents.db"
    patents_store.init_patents_db(db)
    with patents_store.connect(db) as con:
        pid = patents_store.upsert_patent(
            con, "WO2017197051A1.pdf",
            publication_number="WO2017197051A1",
            kind_code="A1",
            publication_date="2017-11-16",
            assignee="Bristol-Myers Squibb",
            title="Cereblon-modulator compounds",
            inventor_names=["Alice Q. Researcher", "Bob B. Inventor"],
            cpc_codes=["C07D 487/04", "A61K 31/4439"],
            n_pages=187,
        )
        assert pid > 0
        rec = patents_store.fetch_patent(con, "WO2017197051A1")
        assert rec is not None
        assert rec["title"] == "Cereblon-modulator compounds"
        assert rec["n_pages"] == 187

        # markush_definitions
        mid = patents_store.insert_markush_definition(
            con, pid,
            claim_number="1",
            scaffold_smiles="[*:1]c1ccc2nc([*:2])sc2c1",
            r_groups=[
                {"label": "R1", "definition_text": "H, alkyl(C1-C6), halo"},
                {"label": "R2", "definition_text": "phenyl optionally substituted with halo"},
            ],
            source_page=12,
        )
        assert mid > 0
        defs = patents_store.fetch_markush_definitions(con, pid)
        assert len(defs) == 1
        import json
        rg = json.loads(defs[0]["r_groups_json"])
        assert rg[0]["label"] == "R1"

        # compounds bulk
        patents_store.insert_compounds_bulk(con, pid, [
            {"compound_id": "ex-1", "label_raw": "Example 1",
             "canonical_smiles": "Cc1ccc2nc(c3ccc(F)cc3)sc2c1"},
            {"compound_id": "ex-2", "label_raw": "Example 2",
             "canonical_smiles": "Cc1ccc2nc(c3ccc(Cl)cc3)sc2c1"},
        ])
        cmpds = patents_store.fetch_compounds(con, pid)
        assert {c["compound_id"] for c in cmpds} == {"ex-1", "ex-2"}

        # glue_components
        gid = patents_store.insert_glue_component(
            con, pid, "ex-1",
            full_smiles="Cc1ccc2nc(c3ccc(F)cc3)sc2c1",
            e3_ligase="CRBN",
            e3_binding_motif_smiles="O=C1NC(=O)C[C@@H]1[*:1]",
            neo_substrate="IKZF1",
            binary_kd_e3_nm=125.0,
            ternary_kd_nm=8.3,
            dc50_nm=42.0,
            dmax_pct=92.0,
        )
        assert gid > 0
        glues = patents_store.fetch_glue_components(con, pid)
        assert len(glues) == 1
        assert glues[0]["e3_ligase"] == "CRBN"
        assert glues[0]["dc50_nm"] == 42.0


# ---- Integration test (requires EPO + LLM) ----

@pytest.mark.skipif(
    not (os.environ.get("EPO_OPS_KEY") and os.environ.get("EPO_OPS_SECRET")),
    reason="EPO_OPS_KEY / EPO_OPS_SECRET not set",
)
@pytest.mark.skipif(
    os.environ.get("EXTRACTOR_RUN_INTEGRATION") != "1",
    reason="set EXTRACTOR_RUN_INTEGRATION=1 to run live LLM tests",
)
def test_extract_known_glue_patent(tmp_path):
    """End-to-end on a known molecular glue publication.

    Defaults to WO2017197051 (BMS / CRBN-modulator family). Override with
    PATENT_NUMBER env var to test a different reference.
    """
    from extractor.patents.pipeline import extract_patent

    number = os.environ.get("PATENT_NUMBER", "WO2017197051")
    db = tmp_path / "patents.db"
    work = tmp_path / "work"
    results = tmp_path / "results"

    result = extract_patent(
        publication_number=number,
        db_path=db,
        work_dir=work,
        result_dir=results,
        fetch_biblio_meta=True,
    )
    assert result.paper_id > 0
    assert result.biblio.get("publication_number")
    # We expect SOMETHING from each agent on a molecular-glue patent
    assert (
        len(result.mol.compounds) > 0
        or len(result.genus.definitions) > 0
    ), "no compounds and no genus — pipeline failed silently"
