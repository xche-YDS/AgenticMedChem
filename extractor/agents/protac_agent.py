"""ProtacAgent — detect PROTAC papers and decompose bifunctional molecules.

Runs AFTER MolAgent (needs compound SMILES). Two steps:
  1. Text heuristic: is this a PROTAC/degrader/molecular glue paper?
  2. If yes, LLM call to decompose each compound into warhead + linker + E3 ligand.

For linker strategy training, the key output is:
  - warhead_smiles with [*:1] attachment point
  - linker_smiles with [*:1] (warhead side) and [*:2] (E3 side)
  - e3_ligand_smiles with [*:2] attachment point
  - linker_type and linker_length metadata
"""
from __future__ import annotations

import logging
import re

from ..llm import call_text
from ..loader import Paper
from .base import (
    MolAgentOutput,
    BioAgentOutput,
    ProtacAgentOutput,
    ProtacComponentRecord,
)

logger = logging.getLogger(__name__)


_PROTAC_KEYWORDS = re.compile(
    r"(?i)\b(?:protac|degrader|bifunctional|molecular\s+glue|cereblon|crbn|"
    r"vhl|von\s+hippel|dc50|dmax|tpd|targeted\s+(?:protein\s+)?degradation|"
    r"e3\s+ligase|ubiquitin|pomalidomide|thalidomide|lenalidomide|"
    r"dcaf1[56]|iap|mdm2)\b"
)

_E3_LIGASE_MAP = {
    "crbn": "CRBN", "cereblon": "CRBN",
    "pomalidomide": "CRBN", "thalidomide": "CRBN", "lenalidomide": "CRBN",
    "avadomide": "CRBN", "cc-885": "CRBN", "cc-220": "CRBN",
    "vhl": "VHL", "von hippel": "VHL",
    "iap": "IAP", "ciap": "IAP",
    "mdm2": "MDM2",
    "dcaf15": "DCAF15", "dcaf16": "DCAF16",
    "keap1": "KEAP1",
}


PROTAC_DECOMPOSE_SCHEMA = {
    "type": "object",
    "properties": {
        "is_protac_paper": {
            "type": "boolean",
            "description": "True if this paper designs PROTAC/degrader/molecular glue molecules.",
        },
        "e3_ligase": {
            "type": "string",
            "description": "Primary E3 ligase used: 'CRBN', 'VHL', 'IAP', 'MDM2', 'DCAF15', etc.",
        },
        "target": {
            "type": "string",
            "description": "Target protein gene symbol (e.g., 'BRD4', 'BTK', 'EGFR').",
        },
        "compounds": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "compound_id": {
                        "type": "string",
                        "description": "Compound label as in the paper.",
                    },
                    "full_smiles": {
                        "type": "string",
                        "description": "Complete PROTAC SMILES (copy from the provided list).",
                    },
                    "warhead_smiles": {
                        "type": "string",
                        "description": "Target-binding warhead fragment with [*:1] at the "
                                       "linker attachment point. Must be a valid SMILES fragment.",
                    },
                    "linker_smiles": {
                        "type": "string",
                        "description": "Linker fragment with [*:1] at warhead attachment and "
                                       "[*:2] at E3 ligand attachment. The linker is the chain "
                                       "connecting warhead to E3 ligand.",
                    },
                    "e3_ligand_smiles": {
                        "type": "string",
                        "description": "E3 ligase-binding ligand fragment with [*:2] at the "
                                       "linker attachment point.",
                    },
                    "linker_type": {
                        "type": "string",
                        "enum": ["alkyl", "PEG", "piperazine", "piperidine",
                                 "triazole", "click", "rigid", "mixed", "other"],
                        "description": "Predominant linker chemistry type.",
                    },
                    "exit_vector_warhead": {
                        "type": "string",
                        "description": "Bond type at warhead-linker junction: "
                                       "'amide', 'ether', 'amine', 'ester', 'C-C', 'click', etc.",
                    },
                    "exit_vector_e3": {
                        "type": "string",
                        "description": "Bond type at E3 ligand-linker junction.",
                    },
                    "notes": {"type": "string"},
                },
                "required": ["compound_id", "warhead_smiles", "linker_smiles",
                             "e3_ligand_smiles", "linker_type"],
            },
        },
    },
    "required": ["is_protac_paper", "compounds"],
}


PROTAC_PROMPT = """You are analyzing a PROTAC / targeted protein degradation paper.

The paper targets **{target}** using **{e3_ligase}** as the E3 ligase.

Below are the compounds extracted from this paper with their SMILES.
For each PROTAC compound, decompose it into three fragments:

1. **warhead_smiles**: The fragment that binds the target protein.
   Mark the linker attachment point with [*:1].
   Example: for a BRD4-targeting PROTAC based on JQ1, the warhead is
   the JQ1-derived fragment with [*:1] where the linker connects.

2. **linker_smiles**: The chain/spacer connecting warhead to E3 ligand.
   Use [*:1] for the warhead attachment and [*:2] for the E3 attachment.
   Example: a PEG3 linker → [*:1]OCCOCCOCCO[*:2]
   Example: a C4 alkyl amide linker → [*:1]C(=O)NCCCCNC(=O)[*:2]

3. **e3_ligand_smiles**: The fragment that binds the E3 ligase.
   Mark the linker attachment point with [*:2].
   Example: for CRBN (pomalidomide-based), the glutarimide-phthalimide
   moiety with [*:2] where the linker attaches (typically at the
   4-amino position of pomalidomide).

Rules:
- The three fragments MUST reassemble to the full SMILES when joined
  at [*:1] and [*:2].
- For linker_type: 'alkyl' = saturated carbon chain, 'PEG' = polyethylene
  glycol (repeating -OCH2CH2-), 'piperazine'/'piperidine' = contains that
  ring in the linker, 'triazole'/'click' = contains 1,2,3-triazole from
  click chemistry, 'rigid' = contains aromatic/rigid spacer, 'mixed' =
  combination of types.
- If a compound is NOT a PROTAC (e.g., a monovalent inhibitor, reference
  compound, or fragment), skip it — do not include in the output.
- exit_vector describes the bond chemistry at each junction (amide, ether,
  amine, ester, C-C, click, carbamate, etc.).

Compounds:
{compound_list}
"""


def is_protac_paper(paper: Paper) -> bool:
    """Quick text check: does this paper involve PROTAC/degrader design?"""
    hits = 0
    for p in range(1, min(paper.n_pages + 1, 6)):  # check first 5 pages
        text = paper.page_text(p)
        hits += len(_PROTAC_KEYWORDS.findall(text))
    return hits >= 3  # need multiple mentions, not just one citation


def _guess_e3_and_target(paper: Paper) -> tuple[str, str]:
    """Guess the E3 ligase and target from paper text."""
    all_text = " ".join(paper.page_text(p) for p in range(1, min(paper.n_pages + 1, 6))).lower()

    e3 = "unknown"
    for keyword, name in _E3_LIGASE_MAP.items():
        if keyword in all_text:
            e3 = name
            break

    # Target is harder — look for "degradation of X" or "X degrader" patterns
    target = "unknown"
    m = re.search(r"(?:degradation of|degrader of|degrading)\s+(\w+)", all_text, re.IGNORECASE)
    if m:
        target = m.group(1).upper()
    else:
        # Try "X-targeting PROTAC"
        m = re.search(r"(\w+)[- ]targeting\s+(?:protac|degrader)", all_text, re.IGNORECASE)
        if m:
            target = m.group(1).upper()

    return e3, target


def _count_heavy_atoms(smi: str) -> int:
    """Count heavy atoms in a SMILES string (excluding dummy atoms)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return 0
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)


def run_protac_agent(
    paper: Paper,
    mol: MolAgentOutput,
    bio: BioAgentOutput,
) -> ProtacAgentOutput:
    """Decompose PROTAC compounds into warhead + linker + E3 ligand."""
    output = ProtacAgentOutput()

    if not is_protac_paper(paper):
        logger.info("ProtacAgent: not a PROTAC paper, skipping")
        return output

    # Gather compounds with SMILES
    compounds_with_smi = [
        c for c in mol.compounds
        if c.canonical_smiles and "[*" not in c.canonical_smiles
    ]
    if not compounds_with_smi:
        logger.warning("ProtacAgent: PROTAC paper but no compounds with SMILES")
        return output

    e3, target = _guess_e3_and_target(paper)
    logger.info("ProtacAgent: detected E3=%s target=%s, %d compounds to decompose",
                e3, target, len(compounds_with_smi))

    # Build compound list for prompt
    compound_lines = []
    for c in compounds_with_smi:
        compound_lines.append(f"  {c.compound_id} ({c.label_raw}): {c.canonical_smiles}")
    compound_list = "\n".join(compound_lines)

    # Cap at ~40k chars
    if len(compound_list) > 40000:
        compound_list = compound_list[:40000] + "\n  [... truncated ...]"

    prompt = PROTAC_PROMPT.format(
        target=target, e3_ligase=e3, compound_list=compound_list,
    )
    result = call_text(prompt, schema=PROTAC_DECOMPOSE_SCHEMA)

    if not isinstance(result, dict) or not result.get("is_protac_paper"):
        logger.info("ProtacAgent: LLM says not a PROTAC paper")
        return output

    # Use LLM-refined e3/target if provided
    e3 = result.get("e3_ligase") or e3
    target = result.get("target") or target

    # Build DC50/Dmax lookup from bio assays
    dc50_lookup: dict[str, float] = {}
    dmax_lookup: dict[str, float] = {}
    for a in bio.assays:
        if a.readout_type == "DC50" and a.value is not None:
            cid = a.compound_id
            # Convert to nM
            val = a.value
            if a.unit and "μm" in a.unit.lower():
                val *= 1000
            dc50_lookup[cid] = val
        elif a.readout_type == "Dmax" and a.value is not None:
            dmax_lookup[a.compound_id] = a.value

    from rdkit import Chem

    for comp in result.get("compounds", []):
        if not isinstance(comp, dict):
            continue
        cid = (comp.get("compound_id") or "").strip()
        if not cid:
            continue

        warhead = (comp.get("warhead_smiles") or "").strip()
        linker = (comp.get("linker_smiles") or "").strip()
        e3_lig = (comp.get("e3_ligand_smiles") or "").strip()

        # Validate each fragment with RDKit
        valid = True
        for name, smi in [("warhead", warhead), ("linker", linker), ("e3_ligand", e3_lig)]:
            if not smi:
                valid = False
                break
            mol_check = Chem.MolFromSmiles(smi)
            if mol_check is None:
                logger.warning("ProtacAgent: %s %s invalid SMILES: %r", cid, name, smi)
                valid = False
                break

        if not valid:
            continue

        # Find full SMILES from MolAgent output
        full_smi = None
        for c in compounds_with_smi:
            if c.label_raw == cid or c.compound_id == cid or c.compound_id.endswith(f"-{cid}"):
                full_smi = c.canonical_smiles
                break

        linker_len = _count_heavy_atoms(linker)

        output.components.append(ProtacComponentRecord(
            compound_id=cid,
            full_smiles=full_smi or comp.get("full_smiles"),
            warhead_smiles=warhead,
            linker_smiles=linker,
            e3_ligand_smiles=e3_lig,
            e3_ligase=e3,
            target=target,
            linker_type=comp.get("linker_type"),
            linker_length=linker_len,
            exit_vector_warhead=comp.get("exit_vector_warhead"),
            exit_vector_e3=comp.get("exit_vector_e3"),
            dc50_nm=dc50_lookup.get(cid),
            dmax_pct=dmax_lookup.get(cid),
            page_num=None,
            notes=comp.get("notes"),
        ))

    logger.info(
        "ProtacAgent: %d PROTAC compounds decomposed (E3=%s, target=%s)",
        len(output.components), e3, target,
    )
    return output
