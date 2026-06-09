"""Post-processor: join Level 1 + Level 2 reactions and enrich for training.

Takes SynAgentOutput (list of ReactionRecords at level 1 and 2) and
produces JoinedReaction records with:
  - Merged SMILES + conditions per step
  - reaction_smiles in "reactants>>product" format
  - reaction_class from reagent signature
  - reagent_smiles where parseable
  - catalyst separated from reagents
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict

from .base import JoinedReaction, ReactionRecord, SynAgentOutput

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Common reagent → SMILES lookup
# ---------------------------------------------------------------------------

REAGENT_SMILES: dict[str, str] = {
    # Coupling / amidation
    "HATU": "On1nnc2cccnc21.[PF-](F)(F)(F)(F)F.C(N(C)C)=[N+](C)C",
    "HBTU": "ON=C(c1ccc(cc1)N(C)C)[N+](C)C.[PF-](F)(F)(F)(F)F",
    "EDC": "CCN=C=NCCCN(C)C",
    "HOBt": "On1nnc2ccccc21",
    "HOAt": "On1nnc2cccnc21",
    "DCC": "C(=NC1CCCCC1)NC1CCCCC1",
    "DIPEA": "CCN(C(C)C)C(C)C",
    "Et3N": "CCN(CC)CC",
    "TEA": "CCN(CC)CC",
    "DIAD": "CC(OC(=O)/N=N/C(=O)OC(C)C)C",
    "Ph3P": "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
    "PPh3": "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
    # Pd catalysts
    "Pd(dppf)Cl2": "[Pd](Cl)(Cl)([P](c1ccccc1)(c1ccccc1)[Fe])[P](c1ccccc1)(c1ccccc1)[Fe]",
    "Pd(PPh3)4": "[Pd]",
    "Pd(OAc)2": "[Pd]",
    "Pd/C": "[Pd]",
    "Pd2(dba)3": "[Pd]",
    "PdCl2": "Cl[Pd]Cl",
    # Bases
    "K2CO3": "[K+].[K+].[O-]C([O-])=O",
    "Cs2CO3": "[Cs+].[Cs+].[O-]C([O-])=O",
    "NaH": "[Na][H]",
    "NaOH": "[Na+].[OH-]",
    "KOH": "[K+].[OH-]",
    "Na2CO3": "[Na+].[Na+].[O-]C([O-])=O",
    "K3PO4": "[K+].[K+].[K+].[O-]P([O-])([O-])=O",
    "NaOtBu": "[Na+].[O-]C(C)(C)C",
    "KOtBu": "[K+].[O-]C(C)(C)C",
    "DBU": "C1CCC2=NCCCN2CC1",
    "DMAP": "CN(C)c1ccncc1",
    # Reducing agents
    "NaBH4": "[Na+].[BH4-]",
    "LiAlH4": "[Li+].[AlH4-]",
    "HCOONH4": "[NH4+].[O-]C=O",
    "SnCl2": "Cl[Sn]Cl",
    # Protecting / deprotecting
    "TFA": "FC(F)(F)C(=O)O",
    "CF3COOH": "FC(F)(F)C(=O)O",
    "Boc2O": "CC(C)(C)OC(=O)OC(=O)OC(C)(C)C",
    "HCl": "Cl",
    # Halogenating / activating
    "SOCl2": "O=S(Cl)Cl",
    "POCl3": "O=P(Cl)(Cl)Cl",
    "NBS": "O=C1CCC(=O)N1Br",
    "NCS": "O=C1CCC(=O)N1Cl",
    # Boronic acids / esters (generic)
    "B2pin2": "B1(OC(C)(C)C(O1)(C)C)B1OC(C)(C)C(O1)(C)C",
    "BPin": "B1OC(C)(C)C(C)(C)O1",
    # Oxidants
    "mCPBA": "OC(=O)c1cccc(Cl)c1",
    "Dess-Martin": "O=IC1(OC(C)=O)(OC(C)=O)OC(=O)c2ccccc21",
    "DDQ": "O=C1C(=O)C(Cl)=C(Cl)C(=O)C1=O",
    "TEMPO": "O=C1CCCC1[N]1CCCC1",
}


# ---------------------------------------------------------------------------
# Reaction class from reagent signature
# ---------------------------------------------------------------------------

# (pattern on reagents text, class name)
_REACTION_CLASS_RULES: list[tuple[str, str]] = [
    # Cross-coupling
    (r"(?i)\b(?:Pd\(dppf\)|Pd\(PPh3\)|Pd2?\(|PdCl2|Pd/C.*(?:boronic|pin|B\(OH\)))", "Suzuki"),
    (r"(?i)\b(?:Pd|Pd2?\().*(?:boronic|pin|B\(OH\)|BPin|B2pin)", "Suzuki"),
    (r"(?i)(?:boronic|pinacol|B\(OH\)2|BPin|B2pin).*\bPd", "Suzuki"),
    (r"(?i)\bPd.*(?:Sn\(|SnBu|tributyltin)", "Stille"),
    (r"(?i)\bPd.*(?:Zn|ZnBr|ZnCl)", "Negishi"),
    (r"(?i)\bPd.*(?:acetylene|alkyne|CuI|Sonogashira)", "Sonogashira"),
    (r"(?i)\bCuI.*Pd|Sonogashira", "Sonogashira"),
    (r"(?i)\bPd.*(?:Heck|acrylate|vinyl|CH=CH)", "Heck"),
    (r"(?i)\bBuchwald|Pd.*(?:amine|NH|NHR|BrettPhos|XPhos|BINAP)", "Buchwald-Hartwig"),
    # Amide / peptide coupling
    (r"(?i)\b(?:HATU|HBTU|EDC|EDCI|DCC|PyBOP|T3P|COMU|CDI).*(?:amine|NH|DIPEA|Et3N)", "amide_coupling"),
    (r"(?i)(?:amine|NH).*\b(?:HATU|HBTU|EDC|DCC)", "amide_coupling"),
    (r"(?i)\bHATU\b|\bHBTU\b|\bEDC\b|\bEDCI\b", "amide_coupling"),
    # SNAr
    (r"(?i)\b(?:Et3N|DIPEA|K2CO3|Cs2CO3|NaH).*(?:isopropanol|iPrOH|DMF|NMP|DMSO).*(?:50|60|70|80|90|100|110|120|reflux)\s*°?\s*C?", "SNAr"),
    (r"(?i)(?:Cl|F).*(?:pyrimidine|pyridine|triazine).*(?:amine|NH)", "SNAr"),
    # Mitsunobu
    (r"(?i)\b(?:DIAD|DEAD).*(?:PPh3|Ph3P)", "Mitsunobu"),
    (r"(?i)\b(?:PPh3|Ph3P).*(?:DIAD|DEAD)", "Mitsunobu"),
    # Reduction
    (r"(?i)\bPd/C.*(?:H2|HCOONH4|ammonium formate)", "catalytic_hydrogenation"),
    (r"(?i)\b(?:H2|HCOONH4|ammonium formate).*Pd/C", "catalytic_hydrogenation"),
    (r"(?i)\bNaBH4|LiAlH4|DIBAL", "reduction"),
    (r"(?i)\b(?:Fe|Zn|SnCl2).*(?:HCl|AcOH|NH4Cl).*(?:NO2|nitro)", "nitro_reduction"),
    # Deprotection
    (r"(?i)\b(?:TFA|CF3COOH|HCl.*dioxane).*(?:Boc|tert-butoxycarbonyl)", "Boc_deprotection"),
    (r"(?i)\bTFA\b|CF3COOH", "Boc_deprotection"),
    (r"(?i)\bTBAF|HF.*pyridine", "silyl_deprotection"),
    # Ester hydrolysis
    (r"(?i)\b(?:NaOH|LiOH|KOH).*(?:MeOH|THF|dioxane)", "ester_hydrolysis"),
    (r"(?i)(?:saponif|hydrolysis).*(?:NaOH|LiOH|KOH)", "ester_hydrolysis"),
    # Alkylation
    (r"(?i)\b(?:K2CO3|Cs2CO3|NaH).*(?:R-Br|R-I|alkyl.*(?:bromide|iodide)|CH3I|BnBr)", "N-alkylation"),
    (r"(?i)\b(?:R-Br|R-I|Br|I).*(?:K2CO3|Cs2CO3|NaH)", "alkylation"),
    # Cyclization
    (r"(?i)\bcycliz|ring.?clos|RCM", "cyclization"),
    # Oxidation
    (r"(?i)\b(?:mCPBA|Dess-Martin|Swern|TEMPO|PDC|PCC|Jones)", "oxidation"),
    # Halogenation
    (r"(?i)\b(?:NBS|NCS|SOCl2|POCl3|oxalyl chloride)", "halogenation"),
]


def classify_reaction(reagents: str | None) -> str | None:
    """Classify a reaction step from its reagent text."""
    if not reagents:
        return None
    for pattern, rxn_class in _REACTION_CLASS_RULES:
        if re.search(pattern, reagents):
            return rxn_class
    return None


# ---------------------------------------------------------------------------
# Catalyst extraction
# ---------------------------------------------------------------------------

_CATALYST_PATTERNS = [
    r"(?i)Pd\(dppf\)Cl2(?:\.DCM)?",
    r"(?i)Pd\(PPh3\)4",
    r"(?i)Pd\(OAc\)2",
    r"(?i)Pd2\(dba\)3",
    r"(?i)PdCl2",
    r"(?i)Pd/C",
    r"(?i)CuI",
    r"(?i)Cu\(OAc\)2",
    r"(?i)RuCl2",
    r"(?i)Grubbs.*catalyst",
    r"(?i)DMAP",
]


def extract_catalyst(reagents: str | None) -> str | None:
    """Pull catalyst name from reagent text."""
    if not reagents:
        return None
    for pat in _CATALYST_PATTERNS:
        m = re.search(pat, reagents)
        if m:
            return m.group(0).strip()
    return None


# ---------------------------------------------------------------------------
# Reagent text → SMILES
# ---------------------------------------------------------------------------

def parse_reagent_smiles(reagents: str | None) -> str | None:
    """Best-effort conversion of reagent text to dot-separated SMILES.

    Tokenises the reagent string on comma/semicolon, looks up each token
    in REAGENT_SMILES, and joins hits with '.'. Returns None if nothing
    matched.
    """
    if not reagents:
        return None
    tokens = re.split(r"[,;/]+", reagents)
    hits = []
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        # Try exact match first
        if tok in REAGENT_SMILES:
            hits.append(REAGENT_SMILES[tok])
            continue
        # Try case-insensitive substring
        tok_lower = tok.lower().strip()
        for name, smi in REAGENT_SMILES.items():
            if name.lower() == tok_lower:
                hits.append(smi)
                break
    return ".".join(hits) if hits else None


# ---------------------------------------------------------------------------
# Build reaction SMILES
# ---------------------------------------------------------------------------

def build_reaction_smiles(
    reactant_smiles: str | None,
    product_smiles: str | None,
    reagent_smiles: str | None = None,
) -> str | None:
    """Build 'reactants>reagents>product' or 'reactants>>product' string.

    Reactant SMILES may contain '.' for multiple reactants — that's fine,
    the format supports it. Returns None if either side is missing.
    """
    if not reactant_smiles or not product_smiles:
        return None
    reagent_part = reagent_smiles or ""
    return f"{reactant_smiles}>{reagent_part}>{product_smiles}"


# ---------------------------------------------------------------------------
# Main processor
# ---------------------------------------------------------------------------

def join_reactions(syn_output: SynAgentOutput) -> list[JoinedReaction]:
    """Merge Level 1 + Level 2, classify, and produce training-ready records.

    Join key: (scheme, step_label). Level 1 provides SMILES, Level 2
    provides conditions. If only one level exists for a step, the other
    fields stay None.
    """
    # Index by (scheme, step_label)
    l1: dict[tuple, ReactionRecord] = {}
    l2: dict[tuple, ReactionRecord] = {}
    for r in syn_output.reactions:
        key = (r.scheme, r.step_label)
        if r.level == 1:
            l1[key] = r
        elif r.level == 2:
            l2[key] = r

    all_keys = sorted(set(l1.keys()) | set(l2.keys()))
    joined: list[JoinedReaction] = []

    for key in all_keys:
        r1 = l1.get(key)
        r2 = l2.get(key)

        reactant_smi = r1.reactant_smiles if r1 else None
        product_smi = r1.product_smiles if r1 else None
        reagents = r2.reagents if r2 else None
        solvent = r2.solvent if r2 else (r1.solvent if r1 else None)
        temperature = r2.temperature if r2 else (r1.temperature if r1 else None)
        time_text = r2.time_text if r2 else (r1.time_text if r1 else None)
        yield_pct = r2.yield_percent if r2 else (r1.yield_percent if r1 else None)
        page_num = r1.page_num if r1 else (r2.page_num if r2 else None)

        # Derived fields
        rxn_class = classify_reaction(reagents)
        catalyst = extract_catalyst(reagents)
        reagent_smi = parse_reagent_smiles(reagents)
        rxn_smiles = build_reaction_smiles(reactant_smi, product_smi, reagent_smi)

        joined.append(JoinedReaction(
            scheme=key[0],
            step_label=key[1],
            reactant_smiles=reactant_smi,
            product_smiles=product_smi,
            reagents=reagents,
            solvent=solvent,
            temperature=temperature,
            time_text=time_text,
            yield_percent=yield_pct,
            page_num=page_num,
            reaction_smiles=rxn_smiles,
            reaction_class=rxn_class,
            reagent_smiles=reagent_smi,
            catalyst=catalyst,
        ))

    logger.info(
        "joined %d reactions (%d with rxn_smiles, %d classified)",
        len(joined),
        sum(1 for j in joined if j.reaction_smiles),
        sum(1 for j in joined if j.reaction_class),
    )
    return joined
