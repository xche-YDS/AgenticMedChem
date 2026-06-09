"""MolecularGlueAgent — molecular-glue decomposition.

Forks ProtacAgent for the TPD class without a linker: molecular glues
bridge an E3 ligase (CRBN, DCAF15, DCAF16, KEAP1, RNF114, …) and a
neo-substrate (IKZF1/3, GSPT1, CK1α, SALL4, BRD9, …) without a covalent
spacer — the whole molecule sits at the protein-protein interface.

Per compound we capture:
  - full_smiles                — the entire glue
  - e3_ligase                  — E3 hijacked
  - e3_binding_motif_smiles    — substructure that contacts the E3 (often
                                 a known scaffold like glutarimide for CRBN)
  - neo_substrate              — target degraded
  - binary_kd_e3_nm            — Kd to E3 alone
  - ternary_kd_nm              — Kd of the ternary complex (key for glues)
  - dc50_nm, dmax_pct          — cellular degradation
"""
from __future__ import annotations

import logging
import re

from ..llm import call_text
from ..loader import Paper
from .base import BioAgentOutput, MolAgentOutput

logger = logging.getLogger(__name__)


_CID_PREFIX_RE = re.compile(
    r"^(?:fig|t\d+|sch\d+|tbl\d+|ex)-",  # MolAgent source prefix
    re.IGNORECASE,
)
_CID_WORD_RE = re.compile(
    r"^(?:compound|cmpd|cpd|example|ex|entry|no\.?|#)\s*",
    re.IGNORECASE,
)


def _norm_cid(s: str | None) -> str:
    """Normalize a compound label so 'Compound 115', 'fig-Compound 115',
    'CMPD-115', '115' all collapse to '115'.

    Strips a MolAgent source prefix ('fig-', 't1-', ...), then a leading
    'Compound'/'Example'/'No.' word, then surrounding punctuation/space,
    and lowercases the remainder.
    """
    if not s:
        return ""
    x = s.strip()
    x = _CID_PREFIX_RE.sub("", x)
    x = _CID_WORD_RE.sub("", x)
    x = x.strip(" .:#-_()").lower()
    return x


_GLUE_KEYWORDS = re.compile(
    r"(?i)\b(?:molecular\s+glue|molecular\s+glue\s+degrader|mgd|celmod|"
    r"glue\s+degrader|monovalent\s+degrader|"
    r"neo[\-\s]?substrate|recruit\s+(?:to\s+)?(?:crbn|cereblon|dcaf1[56])|"
    r"cereblon|crbn|dcaf1[56]|keap1|rnf114|btb/?poz|"
    r"thalidomide|lenalidomide|pomalidomide|avadomide|iberdomide|mezigdomide|"
    r"glutarimide|ikzf[123]|gspt1|sall4|ck1[αa]|brd9|"
    r"targeted\s+protein\s+degradation)\b"
)

# Exclusion patterns — if a compound has a clear linker fragment (PEG,
# polyalkyl chain bridging two recognizable binders), it's a PROTAC not a
# glue. ProtacAgent handles that case.
_PROTAC_KEYWORDS = re.compile(
    r"(?i)\b(?:protac|bifunctional|hetero[\-\s]?bifunctional|"
    r"warhead.*linker|linker.*warhead)\b"
)

_E3_LIGASE_MAP = {
    "crbn": "CRBN", "cereblon": "CRBN",
    "pomalidomide": "CRBN", "thalidomide": "CRBN", "lenalidomide": "CRBN",
    "avadomide": "CRBN", "iberdomide": "CRBN", "mezigdomide": "CRBN",
    "cc-885": "CRBN", "cc-220": "CRBN", "glutarimide": "CRBN",
    "dcaf15": "DCAF15", "dcaf16": "DCAF16",
    "keap1": "KEAP1",
    "rnf114": "RNF114",
    "btb/poz": "BTB-POZ",
}

# Common neo-substrates with simple regex anchors. (Many glue patents
# explicitly name the neo-substrate near the assay description.)
_NEOSUB_MAP = {
    "ikzf1": "IKZF1", "ikzf3": "IKZF3", "ikaros": "IKZF1", "aiolos": "IKZF3",
    "gspt1": "GSPT1", "erf3a": "GSPT1",
    "sall4": "SALL4",
    "ck1α": "CK1A", "ck1a": "CK1A", "csnk1a1": "CK1A",
    "brd9": "BRD9",
    "smarca2": "SMARCA2", "smarca4": "SMARCA4",
    "rbm39": "RBM39",
    "wee1": "WEE1",
    "g±ss": "GSPT1",
}


GLUE_SCHEMA = {
    "type": "object",
    "properties": {
        "is_glue_paper": {
            "type": "boolean",
            "description": "True if this document designs molecular glue degraders "
                           "(monovalent, no linker connecting two distinct binders).",
        },
        "e3_ligase": {
            "type": "string",
            "description": "Primary E3 ligase: 'CRBN','DCAF15','DCAF16','KEAP1','RNF114', etc.",
        },
        "neo_substrate": {
            "type": "string",
            "description": "Protein degraded by the glue, gene symbol when available "
                           "(e.g. 'IKZF1','GSPT1','CK1A','SALL4','BRD9','SMARCA2').",
        },
        "compounds": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "compound_id": {"type": "string"},
                    "full_smiles": {"type": "string"},
                    "e3_binding_motif_smiles": {
                        "type": "string",
                        "description": "Substructure of full_smiles that contacts the E3 "
                                       "(e.g. glutarimide for CRBN, indane-1,3-dione for DCAF15). "
                                       "Use [*:1] where it attaches to the rest of the glue.",
                    },
                    "is_glue": {
                        "type": "boolean",
                        "description": "False if this compound is a tool/reference/PROTAC and "
                                       "should be skipped.",
                    },
                    "notes": {"type": "string"},
                },
                "required": ["compound_id", "is_glue"],
            },
        },
    },
    "required": ["is_glue_paper", "compounds"],
}


GLUE_PROMPT = """You are analyzing a molecular-glue degrader patent or paper.

A molecular glue (MG) is a small monovalent compound that induces a
protein-protein interaction between an E3 ligase and a target ("neo-substrate"),
leading to neo-substrate ubiquitination + proteasomal degradation. UNLIKE
PROTACs, molecular glues do NOT have a linker bridging two distinct binders —
the whole compound sits at the E3-neo-substrate interface.

This document uses **{e3_ligase}** as the E3 ligase, and degrades **{neo_substrate}**
as the neo-substrate.

For each compound, identify the **E3-binding motif** (substructure that
binds the E3), if recognizable. Common motifs:
  - CRBN: glutarimide / phthalimide / isoindolinone (the IMiD chemotype)
  - DCAF15: aryl sulfonamide / indane-1,3-dione (indisulam-class)
  - DCAF16: arylated thiazoles (compound-3 class)
  - KEAP1: cyanoacrylate / vinyl sulfone (covalent)

Return the motif as a SMILES substructure with [*:1] at the bond connecting
it to the rest of the glue. If no motif is identifiable, leave
e3_binding_motif_smiles empty.

If a compound is NOT a glue (e.g. a reference inhibitor, a PROTAC with a
visible linker, a fragment), set `is_glue: false`.

Compounds (compound_id : full_smiles):
{compound_list}
"""


def is_glue_paper(paper: Paper) -> bool:
    """Text-based gate. Strong glue signals + no overwhelming PROTAC signal."""
    glue_hits = 0
    protac_hits = 0
    n_check = min(paper.n_pages, 10)
    for p in range(1, n_check + 1):
        text = paper.page_text(p)
        glue_hits += len(_GLUE_KEYWORDS.findall(text))
        protac_hits += len(_PROTAC_KEYWORDS.findall(text))
    # Need clear glue language; PROTAC mentions are OK in the background section
    # but shouldn't dominate.
    return glue_hits >= 3 and glue_hits >= protac_hits


def _guess_e3_and_neosub(paper: Paper) -> tuple[str, str]:
    """Heuristic: pick the most-frequent E3 / neo-substrate from page text."""
    txt_chunks = [paper.page_text(p) for p in range(1, min(paper.n_pages + 1, 12))]
    text = " ".join(txt_chunks).lower()

    def best(mapping: dict[str, str]) -> str:
        best_name = "unknown"
        best_count = 0
        for keyword, name in mapping.items():
            c = text.count(keyword)
            if c > best_count:
                best_count = c
                best_name = name
        return best_name

    return best(_E3_LIGASE_MAP), best(_NEOSUB_MAP)


def run_glue_agent(
    paper: Paper,
    mol: MolAgentOutput,
    bio: BioAgentOutput,
) -> "GlueAgentOutput":
    """Decompose molecular-glue compounds. Returns empty output if not a
    glue paper or no compound has a usable SMILES.
    """
    from .base import (  # local import to avoid cycles
        GlueComponentRecord,
        GlueAgentOutput,
    )
    output = GlueAgentOutput()

    if not is_glue_paper(paper):
        logger.info("MolecularGlueAgent: not a glue paper, skipping")
        return output

    compounds_with_smi = [
        c for c in mol.compounds
        if c.canonical_smiles and "[*" not in c.canonical_smiles
    ]
    if not compounds_with_smi:
        logger.warning("MolecularGlueAgent: glue paper but no usable SMILES")
        return output

    e3, neo = _guess_e3_and_neosub(paper)
    logger.info(
        "MolecularGlueAgent: detected E3=%s neo-substrate=%s, %d compounds",
        e3, neo, len(compounds_with_smi),
    )

    # Feed the LLM a clean, stable label (label_raw) — NOT the synthetic
    # compound_id. Previously the prompt used "{compound_id} ({label_raw})"
    # and the model echoed the whole string back as the id, producing
    # malformed keys like 'fig-Compound 1 (Compound 1)' that never joined
    # to assays.
    label_to_compound = {c.label_raw: c for c in compounds_with_smi}
    compound_lines = [
        f"  {c.label_raw}: {c.canonical_smiles}"
        for c in compounds_with_smi
    ]
    compound_list = "\n".join(compound_lines)
    if len(compound_list) > 40000:
        compound_list = compound_list[:40000] + "\n  [... truncated ...]"

    prompt = GLUE_PROMPT.format(
        e3_ligase=e3, neo_substrate=neo, compound_list=compound_list,
    )
    result = call_text(prompt, schema=GLUE_SCHEMA)

    if not isinstance(result, dict) or not result.get("is_glue_paper"):
        logger.info("MolecularGlueAgent: LLM says not a glue paper")
        return output

    # Prefer LLM-refined identifications
    e3 = (result.get("e3_ligase") or e3 or "").strip() or e3
    neo = (result.get("neo_substrate") or neo or "").strip() or neo

    # Build bio lookups keyed by a NORMALIZED compound id so
    # "Compound 115" / "fig-Compound 115" / "115" all collide on "115".
    binary_kd: dict[str, tuple[float, str]] = {}
    ternary_kd: dict[str, tuple[float, str]] = {}
    dc50: dict[str, tuple[float, str]] = {}
    dmax: dict[str, float] = {}
    for a in bio.assays:
        if a.value is None:
            continue
        ncid = _norm_cid(a.compound_id)
        if not ncid:
            continue
        rt = (a.readout_type or "").lower()
        if rt == "kd" and a.target and e3 and a.target.upper().startswith(e3):
            binary_kd[ncid] = (a.value, a.unit or "")
        elif rt in ("ternary_kd", "kd_ternary", "ternary-kd"):
            ternary_kd[ncid] = (a.value, a.unit or "")
        elif rt == "dc50":
            dc50[ncid] = (a.value, a.unit or "")
        elif rt == "dmax":
            dmax[ncid] = a.value

    def _to_nm(v: float, unit: str) -> float:
        u = (unit or "").lower()
        if "μm" in u or "um" in u or "micromolar" in u:
            return v * 1000
        if "mm" in u or "millimolar" in u:
            return v * 1_000_000
        return v  # assume nM if unspecified

    from rdkit import Chem

    for comp in result.get("compounds", []):
        if not isinstance(comp, dict) or not comp.get("is_glue", True):
            continue
        raw_cid = (comp.get("compound_id") or "").strip()
        if not raw_cid:
            continue

        # Resolve back to the MolAgent compound. Prefer exact label match,
        # then normalized match (handles "Compound 115" vs "fig-Compound 115").
        matched = label_to_compound.get(raw_cid)
        if matched is None:
            ncid_g = _norm_cid(raw_cid)
            for c in compounds_with_smi:
                if _norm_cid(c.label_raw) == ncid_g or _norm_cid(c.compound_id) == ncid_g:
                    matched = c
                    break
        # Canonical id we store: the MolAgent compound_id so compound_fk
        # resolves in _persist; fall back to the raw label otherwise.
        cid = matched.compound_id if matched else raw_cid
        full_smi = (matched.canonical_smiles if matched else None) or comp.get("full_smiles")

        motif = (comp.get("e3_binding_motif_smiles") or "").strip() or None
        if motif and Chem.MolFromSmiles(motif) is None:
            logger.debug("glue %s: motif SMILES invalid, dropping: %r", cid, motif)
            motif = None

        # Join bio by normalized id
        ncid = _norm_cid(matched.label_raw if matched else raw_cid)
        bkd = binary_kd.get(ncid)
        tkd = ternary_kd.get(ncid)
        dc = dc50.get(ncid)

        output.components.append(GlueComponentRecord(
            compound_id=cid,
            full_smiles=full_smi,
            e3_ligase=e3 or None,
            e3_binding_motif_smiles=motif,
            neo_substrate=neo or None,
            binary_kd_e3_nm=_to_nm(*bkd) if bkd else None,
            ternary_kd_nm=_to_nm(*tkd) if tkd else None,
            dc50_nm=_to_nm(*dc) if dc else None,
            dmax_pct=dmax.get(ncid),
            page_num=None,
            notes=comp.get("notes"),
        ))

    logger.info(
        "MolecularGlueAgent: %d glue compounds (E3=%s, neo=%s)",
        len(output.components), e3, neo,
    )
    return output
