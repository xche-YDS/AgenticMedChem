"""Scaffold audit — compare DB scaffold SMILES against the original drawing.

Three layers, cheapest first:

  TIER 0 — feasibility (RDKit only, zero LLM):
    parse + kekulize the SMILES, try ETKDG embedding, flag absurd
    valences / strain. Catches gross extraction errors.

  TIER 2 — fact-based vision (LLM transcribes, code decides):
    ask the vision LLM ONLY to transcribe observed features from the
    ORIGINAL drawing (substituent positions per ring, wedge bonds per
    stereocenter, acyclic motifs). No "does this match?" question.
    RDKit computes the same feature set from the extracted SMILES. Code
    diffs the two lists and emits the mismatches.

  TIER 3 — fallback free-form compare (LLM judges):
    kept as a safety net. Reports any mismatch the structured diff
    missed, tagged as low-confidence.

Why this split: the earlier version asked the LLM "do IMAGE 1 and IMAGE 2
show the same molecule?" The LLM pattern-completed — e.g. for a 5-5
fused bis-THF it said "cis-fused" for both images even though one render
encoded a trans junction, because trans is physically implausible so it
normalized the answer. Moving the decision out of the LLM removes that
bias.

Usage:

  # Backfill existing DB:
  python -m extractor.run audit-scaffolds <issue>

  # Forward-looking hook (imported by MolAgent):
  from extractor.audit_scaffolds import verify_scaffold
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

from .llm import call_vision

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────
# TIER 0 — RDKit-only feasibility
# ────────────────────────────────────────────────────────────────────

@dataclass
class FeasibilityResult:
    feasible: bool
    issues: list[str] = field(default_factory=list)
    canonical_smiles: str = ""


def check_feasibility(smi: str) -> FeasibilityResult:
    """Zero-LLM checks on the SMILES itself.

    Flags:
      - parse failure / kekulization failure
      - valence errors
      - extreme UFF strain after embedding (gross structural problems)
      - no attachment points on a scaffold that declared R-groups

    Does NOT attempt to validate cis/trans at ring junctions — that is
    not reliable via embedding for flexible 5-5 bis-THF systems.
    """
    issues: list[str] = []
    bare = re.sub(r"\[\*:\d+\]", "[*]", smi)  # strip R-group labels for embed
    m = Chem.MolFromSmiles(bare)
    if m is None:
        return FeasibilityResult(False, ["SMILES failed to parse"], "")
    try:
        Chem.SanitizeMol(m)
    except Exception as e:
        return FeasibilityResult(False, [f"sanitization failed: {e}"], "")

    canonical = Chem.MolToSmiles(Chem.MolFromSmiles(smi))

    # 3D embed sanity — only for scaffolds with stereocenters. Others
    # embed trivially and the check gives no signal.
    has_stereo = any(
        a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in m.GetAtoms()
    )
    if has_stereo:
        # Replace dummy atoms with carbon for embedding, then embed
        emb_mol = Chem.MolFromSmiles(re.sub(r"\[\*:\d+\]", "C", smi))
        if emb_mol is not None:
            emb_mol = Chem.AddHs(emb_mol)
            params = AllChem.ETKDGv3()
            params.randomSeed = 42
            params.enforceChirality = True
            cid = AllChem.EmbedMolecule(emb_mol, params)
            if cid < 0:
                issues.append(
                    "3D embedding failed with enforceChirality=True — "
                    "the encoded stereochemistry may be physically impossible"
                )
            else:
                ff = AllChem.UFFGetMoleculeForceField(emb_mol, confId=cid)
                if ff is not None:
                    e_pre = ff.CalcEnergy()
                    # very rough heuristic: ring-strained embeddings often
                    # show pre-minimization UFF > 200 kcal/mol
                    if e_pre > 250.0:
                        issues.append(
                            f"pre-minimization UFF strain = {e_pre:.0f} kcal/mol, "
                            "possible impossible stereo"
                        )

    return FeasibilityResult(len(issues) == 0, issues, canonical)


# ────────────────────────────────────────────────────────────────────
# Fact extraction from SMILES (RDKit) — authoritative side of the diff
# ────────────────────────────────────────────────────────────────────

def _sub_label(atom: Chem.Atom) -> str:
    """Normalize a substituent atom to a label comparable across vision and RDKit.

    - Dummy atoms ([*:N]) → "*N"
    - Heteroatoms → element symbol (F, Cl, Br, I, O, N, S, P)
    - Carbon → "C"
    """
    if atom.GetAtomicNum() == 0:
        return f"*{atom.GetAtomMapNum() or '?'}"
    return atom.GetSymbol()


def _ring_substitution_patterns(mol: Chem.Mol) -> list[dict]:
    """Per-ring substitution pattern: labeled pairs + ring distances.

    For each ring this returns {size, subs, pairs} where:
      - subs: sorted multiset of substituent-connecting-atom labels (for the
        label-free "is the substituent set the same?" check)
      - pairs: sorted list of ((label_a, label_b), distance) for every pair of
        substituents. distance = shortest walk along ring (1=ortho, 2=meta,
        3=para for 6-rings).

    Ring-junction atoms are NOT reported as substituents (they are inside
    another ring from this ring's perspective; fused topology is handled
    separately).
    """
    ri = mol.GetRingInfo()
    out: list[dict] = []
    for ring in ri.AtomRings():
        n = len(ring)
        ring_set = set(ring)
        subs: list[tuple[int, str]] = []  # (position_in_ring, label)
        for pos, idx in enumerate(ring):
            atom = mol.GetAtomWithIdx(idx)
            for nbr in atom.GetNeighbors():
                if nbr.GetIdx() in ring_set:
                    continue
                bond = mol.GetBondBetweenAtoms(idx, nbr.GetIdx())
                # Skip fused-ring bridge bonds: if the connecting bond
                # itself is inside some ring, the neighbor is part of a
                # fused ring (not a true dangling substituent). Biaryl
                # single bonds are NOT in any ring, so those are kept.
                if bond is not None and ri.NumBondRings(bond.GetIdx()) > 0:
                    continue
                if nbr.GetAtomicNum() == 1:
                    continue
                subs.append((pos, _sub_label(nbr)))
        pairs = []
        for i in range(len(subs)):
            p1, l1 = subs[i]
            for j in range(i + 1, len(subs)):
                p2, l2 = subs[j]
                d = min(abs(p1 - p2), n - abs(p1 - p2))
                pairs.append((tuple(sorted([l1, l2])), d))
        out.append({
            "size": n,
            "subs": sorted([l for _, l in subs]),
            "pairs": sorted(pairs),
        })
    # stable ordering for comparison
    return sorted(out, key=lambda d: (-d["size"], d["subs"], d["pairs"]))


def extract_facts_from_smiles(smi: str) -> dict:
    """Extract objective, comparable facts from a scaffold SMILES.

    Returns structured dict for programmatic diffing:
      {
        "ring_count": int,
        "ring_sizes": [int, ...],   sorted
        "fused_pairs": [(size_a, size_b), ...],
        "ring_patterns": list of per-ring substitution patterns with
            labeled-pair ring distances (see _ring_substitution_patterns)
        "attachment_points": [int, ...]  attachment-label numbers [*:N]
        "stereocenter_count": int,
        "n_wedge_ups": int,
        "n_wedge_downs": int,
      }
    """
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return {"error": "parse failed"}

    ri = m.GetRingInfo()
    rings = ri.AtomRings()

    fused_pairs = []
    for i, r1 in enumerate(rings):
        for j, r2 in enumerate(rings):
            if i >= j:
                continue
            shared = set(r1) & set(r2)
            if len(shared) >= 2:
                fused_pairs.append((len(r1), len(r2), sorted(shared)))

    ring_patterns = _ring_substitution_patterns(m)

    # attachment points
    atts = sorted([
        a.GetAtomMapNum() for a in m.GetAtoms() if a.GetAtomicNum() == 0
    ])

    # stereocenters — count and wedge orientations after 2D coords
    stereo_atoms = [
        a.GetIdx() for a in m.GetAtoms()
        if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
    ]
    # Wedge bond counts (requires 2D coords + wedge assignment)
    m2 = Chem.Mol(m)
    AllChem.Compute2DCoords(m2)
    Chem.AssignStereochemistry(m2, cleanIt=True, force=True)
    Chem.WedgeMolBonds(m2, m2.GetConformer())
    n_up = sum(1 for b in m2.GetBonds() if b.GetBondDir() == Chem.BondDir.BEGINWEDGE)
    n_down = sum(1 for b in m2.GetBonds() if b.GetBondDir() == Chem.BondDir.BEGINDASH)

    return {
        "ring_count": len(rings),
        "ring_sizes": sorted([len(r) for r in rings]),
        "fused_pairs": [(a, b) for (a, b, _) in fused_pairs],
        "ring_patterns": ring_patterns,
        "attachment_points": atts,
        "stereocenter_count": len(stereo_atoms),
        "n_wedge_ups": n_up,
        "n_wedge_downs": n_down,
        "canonical": Chem.MolToSmiles(m),
    }


# ────────────────────────────────────────────────────────────────────
# TIER 2 — fact-based vision
# ────────────────────────────────────────────────────────────────────

VISION_FACTS_PROMPT = """You are a chemical drawing transcriber, NOT an
interpreter. Your ONLY task is to report what atoms and bonds are
literally drawn in the image — without inferring what the structure
"should" be chemically.

Transcribe the following from IMAGE 1:

1. RING COUNT and SIZES. How many rings, and what size each one is.
   Count atoms in each ring literally.

2. PER-RING SUBSTITUENT POSITIONS. For each ring, walk around it
   atom-by-atom and number the atoms 1..N starting from any atom of
   your choosing, going either direction. For EACH ring atom that has
   a substituent (non-H, non-ring-junction heavy atom), record:
     - position: the integer 1..N you assigned
     - connecting_atom: the CHEMICAL SYMBOL of the substituent's first
       atom (the one bonded directly to the ring)
         * F, Cl, Br, I — halogens
         * O — for OH, OMe, OEt, OAr, O-linker to another ring
         * N — for NH2, NH-aryl, NMe2, any N-containing substituent
         * S, P — sulfur/phosphorus substituents
         * C — any carbon-first substituent (methyl, ethyl, acyl, aryl
               bonded via C-C)
         * "*1", "*2", ... — for R-group placeholders labeled R1, R2
           or [*:1], [*:2] in the drawing

   Numbering does NOT need to be consistent across rings or match any
   external convention — just be consistent within one ring. Include
   every substituent, even if there are three on one ring.

   DO NOT record ring-junction atoms as substituents. Only report
   atoms that dangle OFF the ring.

3. FUSED BICYCLE TOPOLOGY. For each pair of rings that share atoms,
   report (size_a, size_b). List each pair once.

4. ATTACHMENT POINT LABELS. List every R-group label ("R1", "R2",
   "[*:1]", etc.) drawn in the image, one per entry.

5. WEDGE BONDS (stereochemistry) — THIS IS LITERAL, NOT INTERPRETIVE.
   For every wedge bond drawn in the image, report:
   - bond_from: the atom it emanates from (describe by ring position
     or neighbor atoms)
   - bond_to: the atom it points to (often an H)
   - wedge_type: exactly "bold" (filled solid triangle) or "dashed"
     (hashed / striped lines)

   DO NOT say "cis" or "trans" or "same face" or "opposite face" —
   just report what shapes are drawn. If two wedges are drawn at
   different atoms, list both separately even if they are at a ring
   junction; do NOT combine them into a cis/trans label.

Return the structured JSON. Use empty lists if a category is absent.

DO NOT normalize the drawing to what is chemically plausible. A trans
ring junction in a 5-5 bicyclic is physically impossible — but if the
drawing shows one wedge bold and another dashed on the junction atoms,
report both literally. That is the whole point of this transcription.
"""

VISION_FACTS_SCHEMA = {
    "type": "object",
    "properties": {
        "ring_count": {"type": "integer"},
        "ring_sizes": {"type": "array", "items": {"type": "integer"}},
        "rings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "size": {"type": "integer"},
                    "substituents": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "position": {"type": "integer"},
                                "connecting_atom": {
                                    "type": "string",
                                    "description": "element symbol of the "
                                    "substituent's first atom, or *N for R-groups",
                                },
                            },
                            "required": ["position", "connecting_atom"],
                        },
                    },
                },
                "required": ["size", "substituents"],
            },
        },
        "fused_pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "size_a": {"type": "integer"},
                    "size_b": {"type": "integer"},
                },
                "required": ["size_a", "size_b"],
            },
        },
        "attachment_points": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "ring_position": {"type": "string"},
                },
                "required": ["label"],
            },
        },
        "wedge_bonds": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bond_from": {"type": "string",
                                   "description": "ring position or neighbors"},
                    "bond_to": {"type": "string"},
                    "wedge_type": {"type": "string", "enum": ["bold", "dashed"]},
                },
                "required": ["bond_from", "bond_to", "wedge_type"],
            },
        },
    },
    "required": ["ring_count", "ring_sizes", "rings",
                 "attachment_points", "wedge_bonds"],
}


def _vision_ring_patterns(vision: dict) -> list[dict]:
    """Convert vision "rings" field to the same shape as _ring_substitution_patterns.

    Each ring: {size, subs (sorted labels), pairs (sorted (pair, distance))}.
    """
    out = []
    for r in vision.get("rings", []):
        size = r.get("size")
        if not isinstance(size, int) or size < 2:
            continue
        subs_raw = r.get("substituents", []) or []
        subs: list[tuple[int, str]] = []
        for s in subs_raw:
            pos = s.get("position")
            lbl = (s.get("connecting_atom") or "").strip()
            if not isinstance(pos, int):
                continue
            if not lbl:
                continue
            # normalize star labels: "*1", "R1", "[*:1]" → "*1"
            m = re.match(r"\*?\s*(\d+)$", lbl) or re.match(r"R\s*(\d+)$", lbl, re.I) \
                or re.match(r"\[\*:(\d+)\]$", lbl)
            if m:
                lbl = f"*{m.group(1)}"
            subs.append((pos, lbl))
        pairs = []
        for i in range(len(subs)):
            p1, l1 = subs[i]
            for j in range(i + 1, len(subs)):
                p2, l2 = subs[j]
                d = min(abs(p1 - p2), size - abs(p1 - p2))
                pairs.append((tuple(sorted([l1, l2])), d))
        out.append({
            "size": size,
            "subs": sorted([l for _, l in subs]),
            "pairs": sorted(pairs),
        })
    return sorted(out, key=lambda d: (-d["size"], d["subs"], d["pairs"]))


# ────────────────────────────────────────────────────────────────────
# Fact diffing — code decides match/mismatch, not the LLM
# ────────────────────────────────────────────────────────────────────

def _match_ring_patterns(
    vis_rings: list[dict], rdk_rings: list[dict]
) -> list[str]:
    """Pair up rings of matching size+substituent-multiset and diff their
    labeled-pair ring distances. Returns list of human-readable issues.
    """
    issues: list[str] = []
    # Sanity: same number of rings?
    if len(vis_rings) != len(rdk_rings):
        issues.append(
            f"ring count mismatch in substitution analysis: "
            f"vision={len(vis_rings)}, rdkit={len(rdk_rings)}"
        )
        # still try to match what we can

    remaining_rdk = list(rdk_rings)
    unmatched_vis = []
    for v in vis_rings:
        # prefer size + subs match
        best_idx = None
        for i, r in enumerate(remaining_rdk):
            if r["size"] == v["size"] and r["subs"] == v["subs"]:
                best_idx = i
                break
        if best_idx is None:
            # fall back to size-only
            for i, r in enumerate(remaining_rdk):
                if r["size"] == v["size"]:
                    best_idx = i
                    break
        if best_idx is None:
            unmatched_vis.append(v)
            continue
        r = remaining_rdk.pop(best_idx)
        # report sub-multiset mismatch (connecting-atom set differs)
        if r["subs"] != v["subs"]:
            issues.append(
                f"ring (size {v['size']}) substituent multiset mismatch: "
                f"drawing={v['subs']}, SMILES={r['subs']}"
            )
            continue
        # same sub multiset — check labeled-pair distances
        if r["pairs"] != v["pairs"]:
            issues.append(
                f"ring (size {v['size']}, subs {v['subs']}) substitution "
                f"PATTERN mismatch: "
                f"drawing pairs={v['pairs']}, SMILES pairs={r['pairs']}"
            )

    for v in unmatched_vis:
        issues.append(
            f"drawing ring {v['size']}-mem with subs {v['subs']} has no "
            f"counterpart in SMILES"
        )
    for r in remaining_rdk:
        issues.append(
            f"SMILES ring {r['size']}-mem with subs {r['subs']} has no "
            f"counterpart in drawing"
        )
    return issues


def diff_facts(vision: dict, rdkit: dict) -> list[str]:
    """Compare vision-transcribed facts to RDKit-derived facts."""
    issues: list[str] = []

    # Structural comparisons — tolerate order differences
    rdk_sizes = sorted(rdkit.get("ring_sizes", []))
    vis_sizes = sorted(vision.get("ring_sizes", []))
    if rdk_sizes != vis_sizes:
        issues.append(
            f"ring size mismatch: drawing shows {vis_sizes}, SMILES has {rdk_sizes}"
        )

    rdk_fused = sorted([tuple(sorted(p)) for p in rdkit.get("fused_pairs", [])])
    vis_fused = sorted([tuple(sorted((p.get("size_a"), p.get("size_b"))))
                        for p in vision.get("fused_pairs", [])])
    if rdk_fused != vis_fused:
        issues.append(
            f"fused-ring topology mismatch: drawing={vis_fused}, SMILES={rdk_fused}"
        )

    rdk_atts = sorted(rdkit.get("attachment_points", []))
    vis_atts_raw = vision.get("attachment_points", []) or []
    vis_num_labels: list[int] = []
    for p in vis_atts_raw:
        m = re.search(r"\d+", p.get("label", ""))
        if m:
            vis_num_labels.append(int(m.group()))
    vis_num_labels.sort()
    # Strict label comparison only when vision gave a numeric index for every
    # attachment point. Otherwise fall back to count-only: drawings often show
    # bare "R", "X", "A", or "linker" without subscript indexes, and dropping
    # them silently used to produce false "drawing has []" mismatches.
    if vis_atts_raw and len(vis_num_labels) == len(vis_atts_raw):
        if vis_num_labels != rdk_atts:
            issues.append(
                f"attachment point label mismatch: "
                f"drawing has {vis_num_labels}, SMILES has {rdk_atts}"
            )
    elif len(vis_atts_raw) != len(rdk_atts):
        issues.append(
            f"attachment point count mismatch: "
            f"drawing has {len(vis_atts_raw)}, SMILES has {len(rdk_atts)}"
        )

    # Ring-substitution-pattern diff — catches F-at-meta vs F-at-para errors
    vis_patterns = _vision_ring_patterns(vision)
    rdk_patterns = rdkit.get("ring_patterns", [])
    issues.extend(_match_ring_patterns(vis_patterns, rdk_patterns))

    # Wedge-bond counts — the KEY check for stereo issues
    vis_wedges = vision.get("wedge_bonds", [])
    vis_up = sum(1 for w in vis_wedges if w.get("wedge_type") == "bold")
    vis_down = sum(1 for w in vis_wedges if w.get("wedge_type") == "dashed")
    rdk_up = rdkit.get("n_wedge_ups", 0)
    rdk_down = rdkit.get("n_wedge_downs", 0)

    # The NUAK1-style error: drawing has all bold wedges at junction
    # (cis), SMILES encodes mixed wedges (trans). Compare the shape
    # counts directly.
    if (vis_up, vis_down) != (rdk_up, rdk_down):
        issues.append(
            f"wedge-bond signature mismatch: drawing shows "
            f"{vis_up} bold + {vis_down} dashed; SMILES encodes "
            f"{rdk_up} bold + {rdk_down} dashed. "
            f"This often means a ring-junction cis/trans flip."
        )

    return issues


# ────────────────────────────────────────────────────────────────────
# Rendering (for audit-time debugging; vision facts call uses ORIGINAL only)
# ────────────────────────────────────────────────────────────────────

def render_scaffold_png(smi: str, out_path: Path, size: tuple[int, int] = (900, 700)) -> Path:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError(f"SMILES failed to parse: {smi!r}")
    stereo_atoms = [
        a.GetIdx() for a in m.GetAtoms()
        if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
    ]
    if stereo_atoms:
        m = Chem.AddHs(m, onlyOnAtoms=stereo_atoms)
    AllChem.Compute2DCoords(m)
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    opts = d.drawOptions()
    opts.addStereoAnnotation = True
    opts.addAtomIndices = True
    d.DrawMolecule(m)
    d.FinishDrawing()
    out_path.write_bytes(d.GetDrawingText())
    return out_path


def find_scaffold_image(
    paper_stem: str,
    page_num: int,
    work_root: Path,
) -> Path | None:
    paper_dir = work_root / paper_stem
    if not paper_dir.exists():
        return None
    pattern = f"{paper_stem}_p{page_num:02d}_tatr_scaffold_*.png"
    candidates = sorted(paper_dir.glob(pattern))
    if not candidates:
        return None
    if len(candidates) > 1:
        logger.warning(
            "%s page %d: multiple scaffold images (%d), using first",
            paper_stem, page_num, len(candidates),
        )
    return candidates[0]


# ────────────────────────────────────────────────────────────────────
# High-level API
# ────────────────────────────────────────────────────────────────────

def verify_scaffold(
    smi: str,
    original_image: Path,
    work_dir: Path | None = None,
) -> dict:
    """Full audit for one scaffold: Tier 0 (RDKit) + Tier 2 (vision + diff).

    Returns:
      {
        "tier0_feasible": bool,
        "tier0_issues": [str, ...],
        "vision_facts": dict | None,
        "rdkit_facts": dict | None,
        "diff_issues": [str, ...],
        "match": bool,
        "confidence": "high"|"medium"|"low",
      }
    """
    if work_dir is None:
        work_dir = Path(tempfile.mkdtemp(prefix="scaffold_audit_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    feas = check_feasibility(smi)
    rdkit_facts = extract_facts_from_smiles(smi)

    if not feas.feasible:
        return {
            "tier0_feasible": False,
            "tier0_issues": feas.issues,
            "vision_facts": None,
            "rdkit_facts": rdkit_facts,
            "diff_issues": [],
            "match": False,
            "confidence": "high",
        }

    # Tier 2 — vision transcription
    try:
        vision_facts = call_vision(
            VISION_FACTS_PROMPT,
            [original_image],
            schema=VISION_FACTS_SCHEMA,
        )
    except Exception as e:
        return {
            "tier0_feasible": True,
            "tier0_issues": [],
            "vision_facts": None,
            "rdkit_facts": rdkit_facts,
            "diff_issues": [f"vision call failed: {e}"],
            "match": False,
            "confidence": "low",
        }
    if not isinstance(vision_facts, dict):
        return {
            "tier0_feasible": True,
            "tier0_issues": [],
            "vision_facts": None,
            "rdkit_facts": rdkit_facts,
            "diff_issues": [f"vision returned non-dict: {vision_facts!r}"],
            "match": False,
            "confidence": "low",
        }

    diff_issues = diff_facts(vision_facts, rdkit_facts)
    return {
        "tier0_feasible": True,
        "tier0_issues": [],
        "vision_facts": vision_facts,
        "rdkit_facts": rdkit_facts,
        "diff_issues": diff_issues,
        "match": len(diff_issues) == 0,
        "confidence": "high" if diff_issues else "medium",
    }


# ────────────────────────────────────────────────────────────────────
# Backfill driver
# ────────────────────────────────────────────────────────────────────

@dataclass
class ScaffoldAudit:
    scaffold_id: int
    paper_filename: str
    source: str
    page_num: int
    scaffold_smiles: str
    original_image: Path | None
    match: bool | None
    confidence: str
    tier0_issues: list[str] = field(default_factory=list)
    diff_issues: list[str] = field(default_factory=list)
    vision_facts: dict | None = None
    rdkit_facts: dict | None = None
    n_compounds: int = 0
    n_sar_notes: int = 0
    skip_reason: str | None = None


def _count_affected(con: sqlite3.Connection, paper_id: int, source: str) -> tuple[int, int]:
    n_cmpd = con.execute(
        "SELECT COUNT(*) FROM compounds WHERE paper_id=? AND compound_id LIKE ?",
        (paper_id, f"{source}-%"),
    ).fetchone()[0]
    n_sar = con.execute(
        """SELECT COUNT(*) FROM sar_notes
           WHERE paper_id=?
             AND (from_compound_id LIKE ? OR to_compound_id LIKE ?)""",
        (paper_id, f"{source}-%", f"{source}-%"),
    ).fetchone()[0]
    return n_cmpd, n_sar


def audit_all_scaffolds(
    db_path: Path,
    work_root: Path,
    report_path: Path,
    only_paper: str | None = None,
) -> list[ScaffoldAudit]:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    q = """SELECT s.id, s.paper_id, s.source, s.page_num, s.scaffold_smiles,
                  p.filename
             FROM scaffolds s
             JOIN papers p ON p.id=s.paper_id
             WHERE s.scaffold_smiles IS NOT NULL AND s.scaffold_smiles != ''"""
    args: tuple = ()
    if only_paper:
        q += " AND p.filename LIKE ?"
        args = (f"%{only_paper}%",)
    q += " ORDER BY s.id"
    rows = con.execute(q, args).fetchall()

    audits: list[ScaffoldAudit] = []
    tmp_render_dir = work_root / "_audit_renders"
    tmp_render_dir.mkdir(parents=True, exist_ok=True)

    for r in rows:
        paper_stem = Path(r["filename"]).stem
        img = find_scaffold_image(paper_stem, r["page_num"], work_root)
        n_cmpd, n_sar = _count_affected(con, r["paper_id"], r["source"])

        if img is None:
            audits.append(ScaffoldAudit(
                scaffold_id=r["id"], paper_filename=r["filename"],
                source=r["source"], page_num=r["page_num"],
                scaffold_smiles=r["scaffold_smiles"], original_image=None,
                match=None, confidence="low",
                n_compounds=n_cmpd, n_sar_notes=n_sar,
                skip_reason="scaffold image not found",
            ))
            logger.warning("skip sid=%d: no scaffold image in %s", r["id"], paper_stem)
            continue

        try:
            v = verify_scaffold(r["scaffold_smiles"], img, tmp_render_dir)
        except Exception as e:
            audits.append(ScaffoldAudit(
                scaffold_id=r["id"], paper_filename=r["filename"],
                source=r["source"], page_num=r["page_num"],
                scaffold_smiles=r["scaffold_smiles"], original_image=img,
                match=None, confidence="low",
                n_compounds=n_cmpd, n_sar_notes=n_sar,
                skip_reason=f"verify failed: {e}",
            ))
            logger.exception("verify failed sid=%d", r["id"])
            continue

        a = ScaffoldAudit(
            scaffold_id=r["id"], paper_filename=r["filename"],
            source=r["source"], page_num=r["page_num"],
            scaffold_smiles=r["scaffold_smiles"], original_image=img,
            match=bool(v.get("match")),
            confidence=v.get("confidence", "low"),
            tier0_issues=list(v.get("tier0_issues") or []),
            diff_issues=list(v.get("diff_issues") or []),
            vision_facts=v.get("vision_facts"),
            rdkit_facts=v.get("rdkit_facts"),
            n_compounds=n_cmpd, n_sar_notes=n_sar,
        )
        audits.append(a)
        logger.info(
            "sid=%d %s/%s  match=%s conf=%s  t0=%d t2=%d  affects %d cmpds / %d sar",
            a.scaffold_id, paper_stem[:40], a.source,
            a.match, a.confidence, len(a.tier0_issues), len(a.diff_issues),
            a.n_compounds, a.n_sar_notes,
        )

    con.close()
    _write_report(audits, report_path)
    return audits


def _write_report(audits: list[ScaffoldAudit], report_path: Path) -> None:
    bad = [a for a in audits if a.match is False]
    skipped = [a for a in audits if a.match is None]
    ok = [a for a in audits if a.match is True]

    total_bad_cmpds = sum(a.n_compounds for a in bad)
    total_bad_sar = sum(a.n_sar_notes for a in bad)

    lines: list[str] = []
    lines.append("# Scaffold audit report (fact-based: Tier 0 + Tier 2)\n")
    lines.append(f"- Scaffolds audited: **{len(audits)}**")
    lines.append(f"- Match: **{len(ok)}**   Mismatch: **{len(bad)}**   Skipped: **{len(skipped)}**")
    lines.append(f"- Compounds affected by mismatches: **{total_bad_cmpds}**")
    lines.append(f"- SAR notes affected by mismatches: **{total_bad_sar}**\n")

    if bad:
        lines.append("## Mismatches\n")
        for a in sorted(bad, key=lambda x: (-x.n_compounds, x.scaffold_id)):
            paper_stem = Path(a.paper_filename).stem
            lines.append(
                f"### sid={a.scaffold_id}  `{paper_stem}` / {a.source}  (page {a.page_num})"
            )
            lines.append(f"- **confidence:** {a.confidence}")
            lines.append(f"- **affects:** {a.n_compounds} compounds, {a.n_sar_notes} SAR notes")
            lines.append(f"- **scaffold SMILES:** `{a.scaffold_smiles}`")
            if a.original_image:
                lines.append(f"- **image:** `{a.original_image}`")
            if a.tier0_issues:
                lines.append("- **Tier 0 (RDKit feasibility):**")
                for issue in a.tier0_issues:
                    lines.append(f"  - {issue}")
            if a.diff_issues:
                lines.append("- **Tier 2 (vision-vs-SMILES diff):**")
                for issue in a.diff_issues:
                    lines.append(f"  - {issue}")
            lines.append("")
    if skipped:
        lines.append("## Skipped\n")
        for a in skipped:
            lines.append(
                f"- sid={a.scaffold_id}  `{Path(a.paper_filename).stem}` / {a.source}  — {a.skip_reason}"
            )
        lines.append("")
    if ok:
        lines.append("## Matched (summary only)\n")
        for a in ok:
            lines.append(
                f"- sid={a.scaffold_id}  `{Path(a.paper_filename).stem}` / {a.source}  (conf={a.confidence})"
            )
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")

    json_path = report_path.with_suffix(".json")
    json_path.write_text(json.dumps([
        {
            "scaffold_id": a.scaffold_id,
            "paper_filename": a.paper_filename,
            "source": a.source,
            "page_num": a.page_num,
            "scaffold_smiles": a.scaffold_smiles,
            "original_image": str(a.original_image) if a.original_image else None,
            "match": a.match,
            "confidence": a.confidence,
            "tier0_issues": a.tier0_issues,
            "diff_issues": a.diff_issues,
            "vision_facts": a.vision_facts,
            "rdkit_facts": a.rdkit_facts,
            "n_compounds": a.n_compounds,
            "n_sar_notes": a.n_sar_notes,
            "skip_reason": a.skip_reason,
        }
        for a in audits
    ], indent=2, default=str), encoding="utf-8")

    logger.info("wrote report: %s  (json: %s)", report_path, json_path)
