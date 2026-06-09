"""Unit tests for continuation-aware Markush table extraction."""
from __future__ import annotations

import os
import pytest


def test_contiguous_table_groups():
    from extractor.patents.sections import SectionIndex
    si = SectionIndex(table_pages={1: [30, 31, 32, 80, 81], 2: [33],
                                   5: [40, 41, 42]})
    g = si.contiguous_table_groups()
    assert g == [(1, [30, 31, 32]), (2, [33]), (5, [40, 41, 42]),
                 (1, [80, 81])]
    # single page + empty
    assert SectionIndex(table_pages={3: [7]}).contiguous_table_groups() \
        == [(3, [7])]
    assert SectionIndex().contiguous_table_groups() == []
    # gap exactly 1 stays contiguous; gap 2 splits
    si2 = SectionIndex(table_pages={1: [10, 11, 13, 16]})
    assert si2.contiguous_table_groups() == [(1, [10, 11]), (1, [13]),
                                             (1, [16])]


def test_run_mol_agent_has_table_groups_param():
    import inspect
    from extractor.agents.mol_agent import run_mol_agent
    assert "table_groups" in inspect.signature(run_mol_agent).parameters


def test_extract_continuation_importable():
    from extractor.agents.mol_agent import (
        extract_sar_table_continuation, _ocsr_row_smiles,
    )
    assert callable(extract_sar_table_continuation)
    assert callable(_ocsr_row_smiles)


def test_ocsr_row_smiles_disabled_returns_none(tmp_path, monkeypatch):
    """With OCSR off, the OCSR-first reader yields None → vision fallback."""
    import extractor.agents.mol_agent as m
    monkeypatch.setattr(m, "_OCSR_HINTS_ENABLED", False)
    p = tmp_path / "strip.png"
    p.write_bytes(b"\x89PNG\r\n")  # not read when OCSR disabled
    assert m._ocsr_row_smiles(p, ["R1", "R2"]) is None


def test_assemble_smiles_with_cached_scaffold():
    """molzip stitches a cached scaffold + per-column R-groups (the
    continuation path reuses this unchanged)."""
    from extractor.agents.mol_agent import assemble_smiles
    from rdkit import Chem
    scaffold = "[*:1]c1ccc([*:2])cc1"          # para-disubstituted benzene
    r = {"R1": "[*:1]C", "R2": "[*:2]O"}
    smi = assemble_smiles(scaffold, r, ["R1", "R2"])
    assert smi is not None
    m = Chem.MolFromSmiles(smi)
    assert m is not None
    # Cc1ccc(O)cc1 — p-cresol
    assert Chem.CanonSmiles(smi) == Chem.CanonSmiles("Cc1ccc(O)cc1")


def test_pipeline_default_on():
    """EXTRACTOR_PATENT_TABLES defaults ON (only '0' disables)."""
    src = open("extractor/patents/pipeline.py").read()
    assert 'os.environ.get("EXTRACTOR_PATENT_TABLES", "1") != "0"' in src
    assert "contiguous_table_groups()" in src
    assert "table_groups=table_groups" in src


def test_no_regression_paper_path():
    """Non-patent path (no table_groups, no restrict_pages) still uses
    the text heuristic — continuation loop only fires with table_groups."""
    src = open("extractor/agents/mol_agent.py").read()
    assert "if table_groups is not None:" in src
    assert "elif restrict_pages is not None:" in src
    assert "pages = find_sar_table_pages(paper)" in src


def test_genus_scaffold_selection_and_cols():
    from extractor.agents.mol_agent import _genus_scaffold
    from extractor.agents.base import MarkushGenusOutput, MarkushGenusRecord
    g = MarkushGenusOutput(definitions=[
        MarkushGenusRecord(claim_number="3",
                           scaffold_smiles="[*:1]c1ccccc1",
                           r_groups=[], source_page=5),
        MarkushGenusRecord(claim_number="1",
                           scaffold_smiles="[*:1]c1ccc([*:2])cc1[*:3]",
                           r_groups=[], source_page=8),
    ])
    assert _genus_scaffold(g) == ("[*:1]c1ccc([*:2])cc1[*:3]",
                                  ["R1", "R2", "R3"])
    # no [*: → rejected
    g2 = MarkushGenusOutput(definitions=[MarkushGenusRecord(
        claim_number="1", scaffold_smiles="c1ccccc1", r_groups=[],
        source_page=1)])
    assert _genus_scaffold(g2) is None
    assert _genus_scaffold(None) is None
    assert _genus_scaffold(MarkushGenusOutput()) is None


def test_genus_driven_assemble():
    from extractor.agents.mol_agent import _genus_scaffold, assemble_smiles
    from extractor.agents.base import MarkushGenusOutput, MarkushGenusRecord
    from rdkit import Chem
    g = MarkushGenusOutput(definitions=[MarkushGenusRecord(
        claim_number="1", scaffold_smiles="[*:1]c1ccc([*:2])cc1",
        r_groups=[], source_page=1)])
    smi, cols = _genus_scaffold(g)
    out = assemble_smiles(smi, {"R1": "[*:1]C", "R2": "[*:2]O"}, cols)
    assert out and Chem.CanonSmiles(out) == Chem.CanonSmiles("Cc1ccc(O)cc1")


def test_run_mol_agent_has_genus_param():
    import inspect
    from extractor.agents.mol_agent import run_mol_agent
    assert "genus" in inspect.signature(run_mol_agent).parameters


def test_normalize_attachment_labels():
    """`[*:R<N>]` (R-name leaked into the map number) → `[*:<N>]`."""
    from extractor.agents.mol_agent import _normalize_attachment_labels
    from rdkit import Chem
    # The exact form that RDKit rejected during the corpus reprocess
    # (US20250115582A1 p4 figure 'Formula (I)').
    bad = ("O=C1CCC(N1[*:R1])C2(N([*:R7])C(=O)c3c([*:R2])c([*:R3])"
           "c([*:R4])c([*:R5])c23)[*:R6]")
    fixed = _normalize_attachment_labels(bad)
    assert "[*:R" not in fixed
    assert Chem.MolFromSmiles(bad) is None      # confirms the bug
    assert Chem.MolFromSmiles(fixed) is not None  # confirms the fix
    # Already-correct labels and bare SMILES pass through untouched.
    assert _normalize_attachment_labels("[*:1]c1ccc([*:2])cc1") \
        == "[*:1]c1ccc([*:2])cc1"
    assert _normalize_attachment_labels("CCO") == "CCO"
    assert _normalize_attachment_labels("") == ""


def test_genus_scaffold_normalizes_rlabel():
    """A genus core captured with `[*:R<N>]` labels is still usable —
    it must not be silently dropped by the attachment-index scan."""
    from extractor.agents.mol_agent import _genus_scaffold
    from extractor.agents.base import MarkushGenusOutput, MarkushGenusRecord
    g = MarkushGenusOutput(definitions=[MarkushGenusRecord(
        claim_number="1", scaffold_smiles="[*:R1]c1ccc([*:R2])cc1",
        r_groups=[], source_page=1)])
    assert _genus_scaffold(g) == ("[*:1]c1ccc([*:2])cc1", ["R1", "R2"])


def test_assemble_smiles_normalizes_rlabel():
    """molzip assembly tolerates `[*:R<N>]` in scaffold and R-groups."""
    from extractor.agents.mol_agent import assemble_smiles
    from rdkit import Chem
    out = assemble_smiles("[*:R1]c1ccc([*:R2])cc1",
                          {"R1": "[*:R1]C", "R2": "[*:R2]O"},
                          ["R1", "R2"])
    assert out and Chem.CanonSmiles(out) == Chem.CanonSmiles("Cc1ccc(O)cc1")
