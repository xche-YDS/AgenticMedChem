"""MolAgent — extract compound SMILES, with careful SAR-table handling.

Two-pass flow for dense SAR tables (PIM/MNK verified):

  PASS 1 (global): vision call on the full table crop, asks ONLY for
     - scaffold structure with [*:N] attachment points
     - ordered R-group column headers ['R1', 'R2', ...]
     - number of data rows + list of compound labels (e.g. ['2a',...,'2o'])
     No per-cell R-group transcription (too dense, model returns empty).

  PASS 2 (per-row): slice the table crop into N equal horizontal strips
     (one per row) and run vision on each strip in parallel. Each strip
     shows ONE row — label + R1 cell + R2 cell + activity values — so
     the R-group structures occupy a large fraction of the image and
     the model reads them reliably. Returns SMILES for each R-group.

  ASSEMBLY: RDKit's molzip fuses scaffold + per-row R-groups at matching
     [*:N] dummy atoms. Returns canonical SMILES. Never let the LLM
     hand-write full SMILES.

Why two passes: we benchmarked this after the PIM/MNK paper. The
single-pass approach returns empty R-groups (model conservatively
declines to transcribe 30 tiny structures from one image) or
hallucinated structures (when forced to commit in prose mode). The
two-pass approach is slower in total wall time but gives correct,
structured answers — see EXPLORATION.md "SAR table pipeline evolution".
"""
from __future__ import annotations

import concurrent.futures as cf
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

from ..llm import LLMTimeoutError, call_vision
from ..loader import Paper
from ..vision.table_detector import detect_structure, detect_tables
from .base import CompoundRecord, MolAgentOutput, ReviewFlag, ScaffoldRecord

logger = logging.getLogger(__name__)

# EXTRACTOR_OCSR_HINTS=1 pre-resolves molecule crops with MolDetv2 +
# MolScribe before each vision call, and passes the resulting SMILES as
# hints in the prompt. The vision model then verifies/refines rather
# than transcribing from scratch. Off by default so existing runs are
# unchanged.
_OCSR_HINTS_ENABLED = os.environ.get("EXTRACTOR_OCSR_HINTS", "0") == "1"


def _ocsr_detect(image_path: Path) -> list[dict]:
    """Thin wrapper: OCSR detect-and-recognize with failure swallowed."""
    if not _OCSR_HINTS_ENABLED:
        return []
    try:
        from ..vision import ocsr
        return ocsr.detect_and_recognize(image_path)
    except Exception as e:
        logger.warning("OCSR call failed on %s: %s", image_path.name, e)
        return []


_MOLSCRIBE_BRACKET_BUG_RE = re.compile(r"\[\d+\[\*:(\d+)\]\]")


def _strip_molscribe_bracket_bug(smi: str) -> str:
    """MolScribe occasionally wraps an already-numbered attachment point
    in another bracket with a stray digit: `[2[*:1]]`, `[7[*:2]]`, etc.
    RDKit rejects these. Strip the outer bracket+digit so the
    attachment point parses normally.
    """
    return _MOLSCRIBE_BRACKET_BUG_RE.sub(r"[*:\1]", smi)


_RLABEL_ATTACH_RE = re.compile(r"\[\*:R(\d+)\]")


def _normalize_attachment_labels(smi: str) -> str:
    """Rewrite non-standard `[*:R<N>]` attachment labels to `[*:<N>]`.

    Vision/genus output sometimes carries the R-group name into the dummy
    atom's map number (`[*:R1]` instead of `[*:1]`). RDKit map numbers
    must be plain integers, so it rejects the entire SMILES — silently
    dropping an otherwise-valid molecule. Strip the stray `R`.
    """
    if not smi:
        return smi
    return _RLABEL_ATTACH_RE.sub(r"[*:\1]", smi)


def _number_attachment_stars(smi: str) -> str:
    """Replace each bare `*` in a SMILES with `[*:1]`, `[*:2]`, …

    MolScribe emits plain `*` atoms where attachment points sit on the
    scaffold. RDKit's molzip needs them numbered to match R-group
    labels, so we renumber left-to-right. Returns '' if the SMILES has
    no `*`. Does not modify already-numbered dummies.
    """
    smi = _strip_molscribe_bracket_bug(smi)
    if "*" not in smi:
        return ""
    # Walk atom-by-atom to find bare `*` not already inside [*:N].
    # Simple sequential regex replacement: number each bare '*' in
    # occurrence order. Skip matches already followed by ':N]'.
    out = []
    i = 0
    n = 1
    while i < len(smi):
        ch = smi[i]
        if ch == "*":
            # Is this already inside [*:N]? Check preceding '[' and
            # look ahead for ':'.
            already_numbered = (
                i > 0 and smi[i - 1] == "[" and
                i + 1 < len(smi) and smi[i + 1] == ":"
            )
            if already_numbered:
                out.append(ch)
            else:
                # Bare '*' — wrap with [*:N]. If preceded by '[', it's
                # like `[*]` — replace the whole bracket.
                if i > 0 and smi[i - 1] == "[" and i + 1 < len(smi) and smi[i + 1] == "]":
                    out.pop()  # drop '['
                    out.append(f"[*:{n}]")
                    i += 1  # skip ']'
                else:
                    out.append(f"[*:{n}]")
                n += 1
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _ocsr_hint_for_scaffold(scaffold_image: Path) -> tuple[str, str]:
    """Return (prompt_hint, fallback_smi) for a scaffold crop.

    `fallback_smi` is the OCSR SMILES with `*` atoms renumbered to
    `[*:N]`, usable directly if the Claude call times out. Empty
    string if OCSR returned nothing usable.
    """
    out = _ocsr_detect(scaffold_image)
    if not out:
        return "", ""
    best = max(out, key=lambda r: r["conf"])
    smi = (best.get("smiles") or "").strip()
    if not smi:
        return "", ""
    fallback = _number_attachment_stars(smi)
    hint = (
        "\n\nOCSR CANDIDATE (from an automated structure-recognizer):\n"
        f"  candidate_smiles: {smi}\n"
        f"  detection_confidence: {best['conf']:.2f}\n"
        f"  smiles_confidence: {best['smiles_confidence']:.2f}\n"
        "Use this as a strong starting point. It may be missing the "
        "[*:N] attachment points (OCSR outputs plain SMILES, so '*' "
        "positions need to be reinterpreted as R-group attachments) "
        "and may have missed fixed substituents, fusion topology, or "
        "stereochemistry. Verify against the drawing atom-by-atom and "
        "return the CORRECTED scaffold with attachment points.\n"
    )
    return hint, fallback


def _ocsr_hint_for_row(
    strip_path: Path, cols: list[str],
) -> tuple[str, list[str]]:
    """Return (prompt_hint, fallback_smis) for a SAR row strip.

    `fallback_smis` has length len(cols): OCSR molecules sorted
    left-to-right, with the leftmost assigned to column 0, padded with
    empty strings if fewer boxes than columns. Each fragment has its
    `*` renumbered to `[*:N]` matching the assigned column.
    """
    out = _ocsr_detect(strip_path)
    if not out:
        return "", []
    items = sorted(out, key=lambda r: (r["xyxy"][0] + r["xyxy"][2]) / 2)
    lines = []
    fallback: list[str] = []
    for i, r in enumerate(items[: len(cols)]):
        xc = (r["xyxy"][0] + r["xyxy"][2]) / 2
        smi = _strip_molscribe_bracket_bug((r.get("smiles") or "").strip())
        if not smi:
            fallback.append("")
            continue
        lines.append(
            f"  - x_center≈{xc:.0f}px  det_conf={r['conf']:.2f}  "
            f"smi_conf={r['smiles_confidence']:.2f}  smiles: {smi}"
        )
        # Renumber bare * atoms to [*:N] where N = column index + 1
        if "*" in smi:
            # Replace all bare stars with [*:i+1]
            replaced = smi.replace("*", f"[*:{i+1}]")
            fallback.append(replaced)
        else:
            fallback.append(smi)
    # Pad to len(cols)
    fallback += [""] * (len(cols) - len(fallback))
    if not lines:
        return "", fallback
    hint = (
        "\n\nOCSR CANDIDATES (from an automated structure-recognizer "
        "run on this strip, sorted left-to-right):\n"
        + "\n".join(lines)
        + f"\n\nAssign each candidate to the correct R-group column "
        f"based on its x-position (first box → {cols[0]}, next → "
        f"{cols[1] if len(cols) > 1 else 'none'}, ...). Convert each "
        "to a fragment SMILES with the matching [*:N] attachment "
        "point. If a candidate looks wrong for its cell, correct it "
        "— but prefer refining the candidate over rewriting from "
        "scratch."
    )
    return hint, fallback


SAR_TABLE_SCHEMA = {
    "type": "object",
    "properties": {
        "is_sar_table": {"type": "boolean"},
        "scaffold_name": {"type": "string"},
        "scaffold_smiles_with_attachment_points": {
            "type": "string",
            "description": "SMILES of the scaffold drawn in the table header, "
                           "with attachment points [*:1], [*:2] etc. marking "
                           "where each R group connects.",
        },
        "r_group_columns": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Column headers such as R1, R2 — in the order they appear.",
        },
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "description": "Compound label as printed, e.g. '2a'"},
                    "r_group_smiles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "One SMILES per R-group column, same order as r_group_columns. "
                                       "Use '[H]' if the cell is H. Use empty string if illegible.",
                    },
                },
                "required": ["label", "r_group_smiles"],
            },
        },
    },
    "required": ["is_sar_table", "scaffold_name",
                 "scaffold_smiles_with_attachment_points",
                 "r_group_columns", "rows"],
}


SAR_TABLE_PROMPT = """You are extracting structured data from a medicinal chemistry SAR table.

Read the attached page image. If it contains a SAR table, extract:
1. The scaffold structure shown in the table header, as SMILES with attachment
   points marked [*:1], [*:2], ... numbered to match the R-group columns
   (R1 → [*:1], R2 → [*:2], etc.). Example: a 4-aminopyrido[3,2-d]pyrimidine
   with R1 at the 4-amino group and R2 at the 2-position might be written
   `c1ncc2nc(N[*:1])nc([*:2])c2n1`.
2. The R-group column headers in order (e.g. ["R1", "R2"]).
3. For each data row: the compound label (e.g. '2a') and the SMILES of each
   R-group in that row, in the same order as the column headers.

Rules for R-group SMILES:
- Every R-group MUST be a fragment with ONE dummy atom `[*:N]` marking the
  attachment point, where N matches the column index (R1 → [*:1], R2 → [*:2]).
- Example: isopropoxy at R1 → `[*:1]OC(C)C`
  Example: cyclohexylmethoxy at R1 → `[*:1]OCC1CCCCC1`
  Example: 1H-pyrazol-4-yl at R2 → `[*:2]c1cn[nH]c1`
- For a hydrogen substituent, use `[*:N][H]` (e.g. `[*:1][H]`).
- For illegible cells, return empty string "".
- Do NOT assemble the full molecule yourself. Only extract scaffold + fragments.
  The caller assembles molecules deterministically via RDKit.

If the page is NOT a SAR table, set is_sar_table=false and return empty rows.
"""


def find_sar_table_pages(paper: Paper) -> list[int]:
    """Scan paper text for likely SAR table pages.

    Heuristic: pages that contain 'Table N' headers alongside R-group
    column language ('R1', 'R2') or inhibitory/activity keywords.
    Returns 1-indexed page numbers.
    """
    # CN patents: "表N" tables; substituent/activity terms in Chinese.
    cjk_table = re.compile(r"表\s*[0-9０-９]")
    cjk_kw = ("取代基", "化合物", "实施例", "抑制", "活性", "结构")
    hits: list[int] = []
    for p in range(1, paper.n_pages + 1):
        raw = paper.page_text(p)
        t = raw.lower()
        has_table_header = (
            ("table" in t and any(f"table {n}" in t for n in "123456789"))
            or cjk_table.search(raw) is not None
        )
        has_rgroup = (" r1" in t or " r2" in t or "r1 " in t or "r2 " in t)
        has_activity = any(k in t for k in ("ic50", "ec50", "%inhibition", "inhibitory"))
        has_cjk = any(k in raw for k in cjk_kw)
        if has_table_header and (has_rgroup or has_activity or has_cjk):
            hits.append(p)
    logger.info("SAR-table candidate pages: %s", hits)
    return hits


def extract_sar_table(paper: Paper, page_num: int, dpi: int = 400) -> dict:
    """Legacy single-pass call. Known to return empty R-groups on dense
    tables — kept for tests and for simple single-compound figures.
    Prefer `extract_sar_table_two_pass()` for dense SAR tables."""
    image = paper.page_image(page_num, dpi=dpi)
    return call_vision(SAR_TABLE_PROMPT, image, schema=SAR_TABLE_SCHEMA)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Figure compound extraction
# ---------------------------------------------------------------------------

FIGURE_COMPOUND_SCHEMA = {
    "type": "object",
    "properties": {
        "has_structures": {
            "type": "boolean",
            "description": "True if the page contains chemical structure "
                           "drawings (2D skeletal formulas). False for pages "
                           "with only bar charts, plots, Western blots, "
                           "microscopy images, docking poses, or 3D renders.",
        },
        "figure_label": {
            "type": "string",
            "description": "Figure number as printed, e.g. 'Figure 1'.",
        },
        "compounds": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Compound name or label as printed "
                                       "(e.g. '1', 'Compound 3', 'sorafenib', "
                                       "'eFT508'). If the structure has no "
                                       "label, use a descriptive name.",
                    },
                    "smiles": {
                        "type": "string",
                        "description": "SMILES of the drawn structure. Read "
                                       "every atom, bond, and stereocenter.",
                    },
                    "role": {
                        "type": "string",
                        "description": "One of: 'known_inhibitor', 'lead', "
                                       "'reference', 'target_compound', "
                                       "'intermediate', 'other'.",
                    },
                },
                "required": ["name", "smiles"],
            },
        },
    },
    "required": ["has_structures", "compounds"],
}


FIGURE_COMPOUND_PROMPT = """You are looking at a page from a medicinal chemistry paper.
This page may contain a FIGURE with chemical structure drawings.

If 2D skeletal structure drawings are present, extract every compound:

1. `name`: the label or name printed next to the structure (e.g. "1",
   "Compound 3", "sorafenib", "eFT508"). Use the exact text from the
   paper. If unlabeled, give a short descriptive name.

2. `smiles`: read the drawn structure atom-by-atom and convert to SMILES.
   Include ALL substituents, stereocenters, and charges visible in the
   drawing. Do NOT guess from memory — read THIS image.

3. `role`: classify as 'known_inhibitor' (prior art / literature compound),
   'lead' (starting point for optimization), 'reference' (comparison
   compound in assays), 'target_compound' (the paper's own optimized
   compound), 'intermediate' (synthetic intermediate), or 'other'.

Rules:
- Extract structures from ALL figures on the page, not just the first one.
- Do NOT extract structures that appear inside SAR tables — those have
  a dedicated extractor. Only extract standalone figure compounds.
- Do NOT extract reaction scheme arrows or reagents — SynAgent handles those.
- If the page has no 2D chemical structure drawings (only plots, gels,
  microscopy, docking poses, 3D renders, etc.), set has_structures=false.
"""


# ---------------------------------------------------------------------------
# Text-based pre-filter — skip pages unlikely to have chemical structures
# ---------------------------------------------------------------------------

# Positive signals: page text suggests drawn 2D structures are present
_STRUCTURE_POSITIVE = re.compile(
    r"(?i)"
    r"(?:"
    # Figure/Scheme captions with chemistry words
    r"(?:figure|fig\.?|scheme|chart)\s*\d+\s*[\.\:]\s*"
    r"(?:.*?"
    r"(?:structur|compound|analog|derivative|inhibitor|design|optimi[sz]|scaffold|"
    r"pharmacophore|lead|SAR|modif|chemical|synth|retrosyn|building.block|"
    r"molecular|fragment|ligand))"
    r"|"
    # Standalone "Scheme N" anywhere (synthesis schemes always have structures)
    r"(?:scheme|sch\.?)\s*\d+"
    r"|"
    # Chemical nomenclature patterns (IUPAC-like)
    r"\b\d+[a-z]-(?:yl|ine|ane|one|ol|ate|ide|amine)\b"
    r"|"
    # References to R-groups on the page (usually means structure is drawn)
    r"R[1-9]\s*[=:]\s"
    r"|"
    # Explicit "chemical structure" / "molecular structure" phrases
    r"(?:chemical|molecular|core|general)\s+structur"
    r"|"
    # Figure captions containing "2D", "structures of"
    r"(?:structures?\s+of|2D\s+structur)"
    r"|"
    # Arrow notation common in scheme captions
    r"(?:synthetic|retrosynthetic)\s+(?:route|pathway|scheme)"
    r"|"
    # Chinese: 实施例N (example), 图N (figure), 化合物 (compound),
    # 制备 (preparation), 结构式/通式 (structural/general formula)
    r"实\s*施\s*例\s*[0-9０-９]"
    r"|图\s*[0-9０-９]"
    r"|化\s*合\s*物\s*[0-9０-９A-Za-z]"
    r"|制\s*备(?:实施例|方法|例)?"
    r"|结\s*构\s*式|通\s*式"
    r")"
)

# Negative signals: pages that are very unlikely to have structures
_STRUCTURE_NEGATIVE = re.compile(
    r"(?i)"
    r"(?:"
    # References/bibliography pages
    r"^\s*(?:references|bibliography|supporting information)\s*$"
    r"|"
    # Methods/experimental that is pure text (>2000 chars with no figure ref)
    r"(?:general\s+(?:methods|procedures|information)|experimental\s+section)"
    r")"
)

# Quick compound-label pattern: "compound 2a", "analog 3b", etc.
_COMPOUND_LABEL = re.compile(
    r"(?i)\b(?:compound|analog(?:ue)?|derivative|inhibitor)\s+\d+[a-z]?\b"
)


def _page_has_structure_signals(text: str) -> bool:
    """Fast text heuristic: does this page likely contain drawn chemical structures?"""
    # Very short pages (headers, TOC) — skip
    if len(text.strip()) < 100:
        return False

    # Positive: explicit structure/scheme captions or chemistry nomenclature
    if _STRUCTURE_POSITIVE.search(text):
        return True

    # Positive: multiple compound labels suggest a figure showing structures
    if len(_COMPOUND_LABEL.findall(text)) >= 2:
        return True

    return False


def find_figure_pages(paper: Paper) -> list[int]:
    """Return pages likely to contain drawn chemical structures.

    Uses a text-based pre-filter to skip pages that are pure text,
    biological data figures, references, etc. This avoids expensive
    LLM vision calls on pages that obviously have no structures.
    """
    candidates = []
    for p in range(1, paper.n_pages + 1):
        text = paper.page_text(p)
        if _page_has_structure_signals(text):
            candidates.append(p)

    logger.info(
        "Figure candidate pages: %d/%d passed text pre-filter",
        len(candidates), paper.n_pages,
    )
    return candidates


def extract_figure_compounds(
    paper: Paper,
    page_num: int,
    dpi: int = 400,
) -> list[dict]:
    """Vision call on a full page to extract standalone compound structures.

    Returns a list of dicts with keys: name, smiles, role.
    Returns empty list if no structures found or on error.
    """
    image = paper.page_image(page_num, dpi=dpi)
    logger.info("figure compound vision call on p%d (%s)", page_num, image.name)
    result = call_vision(
        FIGURE_COMPOUND_PROMPT, image, schema=FIGURE_COMPOUND_SCHEMA,
    )
    if not isinstance(result, dict) or not result.get("has_structures"):
        logger.info("p%d: no figure structures found", page_num)
        return []
    compounds = result.get("compounds", [])
    if not compounds:
        return []

    # Validate each SMILES with RDKit
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    valid = []
    for c in compounds:
        if not isinstance(c, dict):
            continue
        smi = (c.get("smiles") or "").strip()
        name = (c.get("name") or "").strip()
        if not smi or not name:
            continue
        smi = _normalize_attachment_labels(smi)
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            logger.warning(
                "p%d figure compound %r: RDKit rejected SMILES %r",
                page_num, name, smi,
            )
            continue
        # Canonicalize
        c["smiles"] = Chem.MolToSmiles(mol)
        valid.append(c)
    RDLogger.EnableLog("rdApp.*")

    fig_label = (result.get("figure_label") or "").strip()
    logger.info(
        "p%d %s: %d/%d figure compounds validated",
        page_num, fig_label or "figure", len(valid), len(compounds),
    )
    return valid


# ---------------------------------------------------------------------------
# Two-pass SAR table extraction
# ---------------------------------------------------------------------------

GLOBAL_SAR_PROMPT = """You are looking at a SAR (structure-activity relationship) table
from a medicinal chemistry paper. Extract ONLY the global structure:

1. The scaffold drawn in the table header, as SMILES with attachment
   points marked [*:1], [*:2], ... numbered to match the R-group columns
   (R1 → [*:1], R2 → [*:2], etc.).

   CRITICAL — read the scaffold drawing atom-by-atom. In particular:

   (a) FIXED SUBSTITUENTS. The scaffold often has substituents that are
       NOT R-groups and must appear in the scaffold SMILES. These include
       halogens (F, Cl, Br), methyl / methoxy / CF3 groups, oxo groups,
       etc. Look carefully at every ring carbon — any atom label or bond
       emanating from the scaffold (other than the R-group attachment
       points) must be captured. Example: if the drawing shows "F" at
       the 4-position of a phenyl and "[*:1]" at the 2-position, the
       SMILES must include the F — write `[*:1]c1cc(F)ccc1` not
       `[*:1]c1ccccc1`.

   (b) R-GROUP POSITIONS. Where exactly on each ring is the R-group
       attached? Ortho / meta / para matters. Count atoms from a
       reference point (the NH, the ring fusion, etc.) to identify the
       exact attachment position. Do not guess the "typical" position.

   (c) RING FUSION TOPOLOGY. For bicyclic / tricyclic scaffolds, make
       sure the fusion pattern matches the drawing — pyrido[2,3-d]
       vs pyrido[3,2-d] vs pyrido[3,4-d] are different scaffolds.

   (d) STEREOCHEMISTRY. Look for wedge bonds (filled triangle = coming
       toward viewer) and dash bonds (hashed/dashed = going away).
       These indicate stereocenters — encode them with @ and @@ in
       the SMILES. Also encode E/Z double-bond geometry with / and \\.
       Example: a sugar-like ring with two cis ring-junction H's drawn
       as wedge bonds → use [C@@H] at those positions.
       If NO wedge/dash bonds are drawn, leave the center flat.

   Do NOT copy SMILES from any example you remember — read THIS image.

2. The R-group column headers in the order they appear left-to-right
   in the table body (e.g. ["R1", "R2"]).

3. The compound labels for every data row, in top-to-bottom order
   (e.g. ["2a","2b","2c",...,"2o"]). Do NOT include reference/control
   rows (like "eFT508", "TP-3654", or a standalone "1") — only the
   numbered analogs that share the scaffold.

Do NOT transcribe the individual R-group cells. That is handled by a
separate pass.

IMPORTANT: The scaffold SMILES MUST contain [*:N] attachment points for
every R-group column. Without these, compounds cannot be assembled.
Do NOT return "N/A" or empty for the scaffold — always give your best
reading.

If the image does NOT contain a SAR table, set is_sar_table=false and
return empty fields.
"""

SCAFFOLD_PROMPT = """You are looking at the scaffold drawing from a SAR table
in a medicinal chemistry paper. This is a ZOOMED-IN crop showing only
the generic structure drawn above the data table (plus possibly a
table title).

Return the scaffold as SMILES with attachment points marked [*:1],
[*:2], ... numbered to match the R-group labels drawn on the scaffold
(R1 → [*:1], R2 → [*:2], etc.).

Read the drawing atom-by-atom. In particular:

(a) FIXED SUBSTITUENTS. Halogens (F, Cl, Br), methyl, methoxy, CF3,
    oxo etc. drawn on the scaffold are NOT R-groups and must appear
    in the scaffold SMILES. Example: a phenyl with "F" drawn at
    position 4 and "R1" at position 2 becomes `[*:1]c1cc(F)ccc1`
    (not `[*:1]c1ccccc1`).

(b) EXACT R-GROUP POSITIONS. Ortho / meta / para matters. Count atoms
    from a reference point (the NH, the ring fusion) to identify the
    exact attachment carbon. Do not guess the "typical" position.

(c) RING FUSION TOPOLOGY. Pyrido[2,3-d] vs pyrido[3,2-d] vs
    pyrido[3,4-d]pyrimidines have different nitrogen positions — get
    the fusion pattern right.

(d) STEREOCHEMISTRY. Look for wedge bonds (filled triangle) and dash
    bonds (hashed/dashed lines). These indicate stereocenters — encode
    them as @ and @@ in the SMILES. Also encode E/Z geometry on double
    bonds with / and \\. Example: a dioxolane sugar with two cis
    ring-junction H's → [C@@H]. If no wedge/dash is drawn, leave flat.

(e) ATTACHMENT POINTS ARE MANDATORY. Every R-group label (R1, R2, ...)
    drawn on the scaffold MUST appear as a [*:N] dummy atom in the
    SMILES. Without attachment points, R-groups cannot be assembled.
    Example with R1 and R2: `[*:1]c1ccc([*:2])nc1`

IMPORTANT: You MUST always return a valid SMILES string. Do NOT return
"N/A", "NONE_VISIBLE", or an empty string. Even if the drawing is
small or partly obscured, give your best reading. The downstream
pipeline requires a SMILES to assemble compounds.

Before committing, describe the scaffold in a 1-2 sentence prose
reading in the `notes` field so your own answer is forced to be
self-consistent with what you see. Then write the SMILES.
"""

SCAFFOLD_SCHEMA = {
    "type": "object",
    "properties": {
        "scaffold_name": {"type": "string"},
        "scaffold_smiles_with_attachment_points": {"type": "string"},
        "notes": {
            "type": "string",
            "description": "Prose description of what you see in the drawing, "
                           "including every fixed substituent and R-group position.",
        },
    },
    "required": ["scaffold_smiles_with_attachment_points"],
}


SCAFFOLD_RETRY_SUFFIX = """

RETRY: Your previous attempt returned:
  {prev_smi}
Problem: {reason}.

Read the drawing AGAIN from scratch. Pay particular attention to:

1. ATTACHMENT POINTS. Every R-group label drawn on the scaffold (R1, R2,
   etc.) MUST become a [*:N] in the SMILES (R1→[*:1], R2→[*:2]). Replace
   the R-group label position with the dummy atom. If you returned a
   complete molecule without [*:N], you forgot to mark the R-group
   positions. If you returned empty/N/A, look more carefully at the image.

2. RING SIZE. A 6-membered aromatic ring has 6 atoms (not 5, not 7).
   Fused bicycles like pyrido[3,2-d]pyrimidine are 6,6-fused — two
   6-membered rings sharing an edge.

3. FUSION TOPOLOGY. For pyrido[3,2-d]pyrimidine the pyridine nitrogen
   sits adjacent to the ring-fusion carbon (C4a), the pyrimidine has
   two nitrogens at positions 1 and 3. Count the atoms explicitly
   before writing the SMILES.

4. AROMATIC VALENCES. Every lowercase (aromatic) atom must participate
   in a valid π-system. "Can't kekulize" means the ring topology has a
   valence mismatch — typically a carbon where a nitrogen should be or
   the wrong ring size.

In the `notes` field, first list every ring atom explicitly (e.g.
"N1-C2-N3-C4-C4a-C8a for the pyrimidine; C4a-N5-C6-C7-C8-C8a for the
pyridine"), then commit to the corrected SMILES. Remember: R-group
positions → [*:N] dummy atoms.
"""


def _validate_scaffold_smi(smi: str) -> tuple[bool, str]:
    """Parse a scaffold SMILES with RDKit and report any failure.

    Returns (ok, reason). `ok=True` only when MolFromSmiles returns a
    non-None mol AND the mol contains at least one [*:N] dummy atom
    (otherwise pass 2 can't attach R-groups).
    """
    if not smi:
        return False, "empty SMILES"
    from rdkit import Chem
    from rdkit import RDLogger
    # Silence RDKit's own warnings during validation — we produce our
    # own logger.warning messages with context.
    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(smi)
    finally:
        RDLogger.EnableLog("rdApp.*")
    if mol is None:
        return False, "MolFromSmiles returned None (parse/kekulize failure)"
    n_dummy = sum(
        1 for a in mol.GetAtoms()
        if a.GetAtomicNum() == 0 and a.GetAtomMapNum() > 0
    )
    if n_dummy == 0:
        return False, "no [*:N] attachment points found"
    return True, ""


GLOBAL_SAR_SCHEMA = {
    "type": "object",
    "properties": {
        "is_sar_table": {"type": "boolean"},
        "scaffold_name": {"type": "string"},
        "scaffold_smiles_with_attachment_points": {"type": "string"},
        "r_group_columns": {
            "type": "array", "items": {"type": "string"},
        },
        "compound_labels": {
            "type": "array", "items": {"type": "string"},
            "description": "Labels of the N numbered analogs, top-to-bottom, "
                           "excluding reference/control rows.",
        },
    },
    "required": ["is_sar_table", "scaffold_smiles_with_attachment_points",
                 "r_group_columns", "compound_labels"],
}


ROW_SAR_PROMPT_TMPL = """This image is a single row from a SAR table in a medicinal
chemistry paper. The row shows compound "{label}" with columns: {cols_str}.

For each R-group column, extract the substituent shown in the cell as a
SMILES fragment. The asterisk (*) in the cell drawing marks the
attachment point to the scaffold.

Rules:
- Write each R-group as a fragment SMILES with ONE dummy atom [*:N]
  at the attachment point. N must match the column index:
  {col_map_str}.
- Example: isopropoxy in R1 → `[*:1]OC(C)C`.
- Example: 4-aminopiperidin-1-yl in R2 → `[*:2]N1CCC(N)CC1`.
- Example: 1H-pyrazol-4-yl in R2 → `[*:2]c1cn[nH]c1`.
- If the cell is a hydrogen placeholder, write `[*:N][H]`.
- STEREOCHEMISTRY: if a wedge bond (filled triangle) or dash bond
  (hashed line) is drawn in the R-group cell, encode the stereocenter
  with @ or @@ in the fragment SMILES. If the cell shows E/Z geometry
  on a double bond, use / and \\.
- Commit to your best reading even if the sketch is small — do NOT
  return empty string unless the cell is completely blank. Your output
  is deterministically assembled via RDKit, so getting the fragment
  right is more important than being cautious.

Return a SMILES string for EACH of {n_cols} columns, in order.
"""

ROW_SAR_SCHEMA = {
    "type": "object",
    "properties": {
        "r_group_smiles": {
            "type": "array",
            "items": {"type": "string"},
            "description": "One SMILES fragment per column, same order as cols.",
        },
        "notes": {"type": "string"},
    },
    "required": ["r_group_smiles"],
}


@dataclass
class TableLocation:
    """Minimal spec: just where in the paper to look.

    Everything else (table bbox, row boundaries, column structure) is
    auto-detected by Microsoft's Table Transformer (TATR).

    `dpi` is the resolution used for the actual LLM vision calls —
    higher means structures are easier to read but images are bigger.
    `detection_dpi` is used only for TATR table detection (lower is
    fine and faster because TATR resizes inputs internally).

    `top_pad_px` is extra padding added above the TATR bbox so the
    generic scaffold drawing (which medchem papers place ABOVE the
    tabular data) gets included in the global-pass crop. TATR itself
    considers the "table" to start at the column headers, so without
    this extra headroom the scaffold is clipped off.
    """
    page_num: int
    dpi: int = 400
    detection_dpi: int = 200
    table_index: int = 0          # which detected table on the page (0 = topmost)
    bbox_pad_px: int = 40         # padding added to TATR detection bbox (low-DPI)
    top_pad_px: int = 300         # extra top padding to include scaffold drawing
    n_rows: int | None = None     # optional sanity check against vision label count
    cont_cols: list[str] | None = None  # cached R-group columns (continuation pages)


def _row_strip(
    table_image: Path,
    row_index: int,
    bounds: tuple[int, int],
    pad_px: int = 15,
) -> Path:
    """Slice a single row out of the table crop into its own PNG."""
    from PIL import Image  # lazy import
    im = Image.open(table_image)
    y0 = max(0, bounds[0] - pad_px)
    y1 = min(im.height, bounds[1] + pad_px)
    strip = im.crop((0, y0, im.width, y1))
    out = table_image.parent / f"{table_image.stem}_row{row_index:02d}.png"
    strip.save(out)
    return out


def _extract_scaffold_from_crop(
    scaffold_image: Path,
    max_retries: int = 2,
) -> tuple[str, str, str]:
    """Focused scaffold reading with RDKit-backed validation + retry.

    Returns (name, smiles, notes). If every attempt produces an invalid
    SMILES (parse failure, kekulization failure, or no attachment
    points), returns ("", "", "") — the caller should treat this as
    "no scaffold" and skip the table.

    Retry strategy: on RDKit rejection, re-run the vision call with
    SCAFFOLD_RETRY_SUFFIX appended to the prompt, showing the previous
    bad SMILES and the rejection reason. Capped at `max_retries`
    additional calls.
    """
    ocsr_hint, ocsr_fallback_smi = _ocsr_hint_for_scaffold(scaffold_image)
    # OCSR-FIRST: if MolScribe already read a valid scaffold (with usable
    # [*:N] attachment points), use it directly and skip the Claude
    # vision call entirely. This is the scaffold half of "OCR scaffold +
    # R-groups separately, RDKit-stitch" — it removes the 240 s
    # scaffold-vision timeout that zeroed patent table extraction.
    if _OCSR_HINTS_ENABLED and ocsr_fallback_smi:
        ok, reason = _validate_scaffold_smi(ocsr_fallback_smi)
        if ok:
            logger.info(
                "scaffold OCSR-first (valid, no LLM): %s",
                ocsr_fallback_smi[:80],
            )
            return "", ocsr_fallback_smi, "(OCSR-first)"
        logger.info("scaffold OCSR candidate invalid (%s) — vision", reason)
    base_prompt = SCAFFOLD_PROMPT + ocsr_hint
    prompt = base_prompt
    prev_smi = ""
    prev_reason = ""
    empty_count = 0
    for attempt in range(max_retries + 1):
        if attempt > 0:
            prompt = base_prompt + SCAFFOLD_RETRY_SUFFIX.format(
                prev_smi=prev_smi or "(empty)", reason=prev_reason,
            )
            logger.info(
                "scaffold retry %d/%d (prev=%r reason=%s)",
                attempt, max_retries, prev_smi, prev_reason,
            )
        try:
            result = call_vision(
                prompt, scaffold_image, schema=SCAFFOLD_SCHEMA,
                timeout=240,
            )
        except LLMTimeoutError:
            if ocsr_fallback_smi:
                ok, reason = _validate_scaffold_smi(ocsr_fallback_smi)
                if ok:
                    logger.warning(
                        "scaffold vision timed out — using OCSR fallback: %s",
                        ocsr_fallback_smi[:80],
                    )
                    return "", ocsr_fallback_smi, "(OCSR fallback)"
                logger.warning(
                    "scaffold vision timed out; OCSR fallback invalid: %s (%s)",
                    ocsr_fallback_smi[:80], reason,
                )
            logger.warning("scaffold vision timed out, no OCSR fallback")
            return "", "", ""
        if not isinstance(result, dict):
            prev_smi, prev_reason = "", "call_vision returned non-dict"
            continue
        name = result.get("scaffold_name") or ""
        smi = (result.get("scaffold_smiles_with_attachment_points") or "").strip()
        notes = result.get("notes") or ""
        # Treat "N/A", "NONE_VISIBLE" etc. as empty
        if smi.upper() in ("N/A", "NONE_VISIBLE", "NONE", "NA", "NULL"):
            smi = ""
        if not smi:
            empty_count += 1
            # First empty → retry (model may have been overly cautious).
            # Two consecutive empties → likely no scaffold in this crop.
            if empty_count >= 2:
                logger.info(
                    "scaffold returned empty %d times — treating as 'no scaffold'",
                    empty_count,
                )
                return "", "", notes
            prev_smi, prev_reason = "", "returned empty/N/A — please try harder"
            continue
        ok, reason = _validate_scaffold_smi(smi)
        if ok:
            if attempt > 0:
                logger.info("scaffold retry %d/%d succeeded", attempt, max_retries)
            return name, smi, notes
        logger.warning(
            "scaffold attempt %d rejected by RDKit: %s (smi=%r)",
            attempt + 1, reason, smi,
        )
        prev_smi, prev_reason = smi, reason
    logger.error(
        "scaffold extraction failed after %d attempts — last smi=%r reason=%s",
        max_retries + 1, prev_smi, prev_reason,
    )
    return "", "", ""


def _locate_table_bboxes_pdf(
    paper: Paper,
    page_num: int,
    detection_dpi: int,
    table_index: int,
    pad_px: int,
    top_pad_px: int,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Run TATR detection and return (wide_bbox, tight_bbox) in PDF points.

    The tight bbox is the TATR-detected table region with uniform
    `pad_px` padding — used for row detection and slicing.

    The wide bbox extends `top_pad_px` further above to include the
    scaffold drawing that medchem papers place above the tabular data.
    TATR treats the column-header row as the top of the table and
    excludes the scaffold, so we add headroom manually.

    All paddings are in pixels at `detection_dpi`; output is in PDF
    points via `pts = px * 72 / dpi`.
    """
    from PIL import Image
    page_img_path = paper.page_image(page_num, dpi=detection_dpi)
    page_img = Image.open(page_img_path)
    tables = detect_tables(page_img)
    if not tables:
        raise RuntimeError(f"TATR found no tables on page {page_num}")
    if table_index >= len(tables):
        raise IndexError(
            f"table_index={table_index} but only {len(tables)} tables found",
        )
    tb = tables[table_index]
    x0, y0, x1, y1 = tb.bbox
    w, h = page_img.size

    # Tight bbox: uniform padding
    tx0 = max(0, x0 - pad_px)
    ty0 = max(0, y0 - pad_px)
    tx1 = min(w, x1 + pad_px)
    ty1 = min(h, y1 + pad_px)

    # Wide bbox: same as tight but with more headroom above
    wy0 = max(0, y0 - top_pad_px)
    wide = (tx0, wy0, tx1, ty1)
    tight = (tx0, ty0, tx1, ty1)

    scale = 72.0 / detection_dpi
    wide_pdf = tuple(v * scale for v in wide)
    tight_pdf = tuple(v * scale for v in tight)
    logger.info(
        "TATR table %d/%d p%d score=%.3f tight_px=%s wide_px=%s",
        table_index, len(tables), page_num, tb.score, tight, wide,
    )
    return wide_pdf, tight_pdf  # type: ignore[return-value]


def _ocsr_row_smiles(strip_path: Path, cols: list[str]) -> list[str] | None:
    """OCSR-first per-row reader: MolScribe/MolDetv2 reads each drawn
    R-group cell deterministically (no LLM). Returns per-column SMILES
    ONLY if every column is filled with an RDKit-valid fragment;
    otherwise None so the caller falls back to the Claude-vision row
    call. This is the speed win for multi-page Markush tables — most
    cells are simple drawn fragments MolScribe reads cleanly.
    """
    if not _OCSR_HINTS_ENABLED:
        return None
    _, fallback = _ocsr_hint_for_row(strip_path, cols)
    if not fallback or len(fallback) != len(cols):
        return None
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    for smi in fallback:
        if not smi or Chem.MolFromSmiles(smi) is None:
            return None  # any blank/garbled cell → use vision
    return list(fallback)


def _extract_row_smiles(
    strip_path: Path,
    label: str,
    cols: list[str],
) -> list[str]:
    """Per-row R-group reader. OCSR-first (free/fast); Claude vision
    fallback when OCSR can't fill every cell with a valid fragment."""
    ocsr_only = _ocsr_row_smiles(strip_path, cols)
    if ocsr_only is not None:
        logger.info("row %s: OCSR-only (all %d cols valid, no LLM)",
                    label, len(cols))
        return ocsr_only
    cols_str = ", ".join(cols)
    col_map_str = "; ".join(f"{c} → [*:{i}]" for i, c in enumerate(cols, start=1))
    ocsr_hint, ocsr_fallback = _ocsr_hint_for_row(strip_path, cols)
    prompt = ROW_SAR_PROMPT_TMPL.format(
        label=label, cols_str=cols_str,
        col_map_str=col_map_str, n_cols=len(cols),
    ) + ocsr_hint
    try:
        result = call_vision(
            prompt, strip_path, schema=ROW_SAR_SCHEMA,
            # inherit the module default (claude-opus-4-7) — see llm.MODEL
            timeout=180,
        )
    except LLMTimeoutError:
        if any(ocsr_fallback):
            logger.warning(
                "row %s: vision timed out — using OCSR fallback (%d/%d filled)",
                label,
                sum(1 for s in ocsr_fallback if s),
                len(cols),
            )
            return list(ocsr_fallback)
        logger.warning("row %s: vision timed out, no OCSR fallback", label)
        return [""] * len(cols)
    smis = result.get("r_group_smiles", []) if isinstance(result, dict) else []
    # pad/truncate to cols length
    smis = list(smis) + [""] * (len(cols) - len(smis))
    return smis[: len(cols)]


def extract_sar_table_two_pass(
    paper: Paper,
    location: TableLocation,
    max_workers: int = 4,
) -> dict:
    """Two-pass SAR extraction, fully auto-located via TATR.

    Steps:
      1. TATR detects the table bbox on the rendered page
      2. Render the table region at `location.dpi` for legible structures
      3. Global LLM vision call → scaffold + columns + compound labels
      4. TATR detects row bboxes inside the high-DPI table crop
      5. Filter TATR header rows, truncate trailing rows to match the
         vision label count (drops reference compounds & footnotes)
      6. Per-row LLM vision calls in parallel → R-group SMILES
    """
    from PIL import Image

    # ---- locate table via TATR ----
    wide_bbox_pdf, tight_bbox_pdf = _locate_table_bboxes_pdf(
        paper,
        page_num=location.page_num,
        detection_dpi=location.detection_dpi,
        table_index=location.table_index,
        pad_px=location.bbox_pad_px,
        top_pad_px=location.top_pad_px,
    )
    # Wide crop for the global pass (includes scaffold drawing above)
    wide_image = paper.crop_image(
        location.page_num,
        bbox=wide_bbox_pdf,
        dpi=location.dpi,
        tag="tatr_wide",
    )
    # Tight crop for row detection + slicing (table body only)
    tight_image = paper.crop_image(
        location.page_num,
        bbox=tight_bbox_pdf,
        dpi=location.dpi,
        tag="tatr_tight",
    )
    # Scaffold-only crop: the region between the wide crop top and the
    # tight crop top. This is the headroom added by `top_pad_px` and
    # contains just the scaffold drawing (+ possibly the table title).
    scaffold_bbox_pdf = (
        wide_bbox_pdf[0], wide_bbox_pdf[1],
        wide_bbox_pdf[2], tight_bbox_pdf[1],
    )
    scaffold_image = paper.crop_image(
        location.page_num,
        bbox=scaffold_bbox_pdf,
        dpi=location.dpi,
        tag="tatr_scaffold",
    )

    # ---- pass 1a: focused scaffold read ----
    logger.info("pass 1a: scaffold vision call on %s", scaffold_image.name)
    scaffold_name, scaffold_smi, scaffold_notes = _extract_scaffold_from_crop(
        scaffold_image,
    )
    logger.info("scaffold: %s", scaffold_smi)
    if scaffold_notes:
        logger.info("scaffold notes: %s", scaffold_notes)

    # ---- pass 1b: columns + compound labels (global pass) ----
    logger.info("pass 1b: columns+labels vision call on %s", wide_image.name)
    try:
        global_result = call_vision(
            GLOBAL_SAR_PROMPT, wide_image, schema=GLOBAL_SAR_SCHEMA,
            timeout=240,
        )
    except LLMTimeoutError:
        logger.warning("pass 1b columns+labels timed out at 240s — table skipped")
        return {"is_sar_table": False, "rows": []}
    if not isinstance(global_result, dict) or not global_result.get("is_sar_table"):
        logger.warning("global pass: not a SAR table")
        return {"is_sar_table": False, "rows": []}

    # Prefer the focused scaffold read (RDKit validated + retried).
    # If it failed, try the global-pass SMILES as fallback — validate
    # it through the same RDKit check before trusting it.
    if not scaffold_smi:
        global_smi = (global_result.get("scaffold_smiles_with_attachment_points") or "").strip()
        if global_smi:
            ok, reason = _validate_scaffold_smi(global_smi)
            if ok:
                scaffold_smi = global_smi
                logger.info("scaffold fallback from global pass: %s", scaffold_smi[:80])
            else:
                logger.info("global-pass scaffold also invalid: %s (%s)", global_smi[:80], reason)
    if not scaffold_name:
        scaffold_name = global_result.get("scaffold_name") or ""
    cols = list(global_result.get("r_group_columns", []))
    labels_from_vision = list(global_result.get("compound_labels", []))

    # ---- detect rows inside the tight high-DPI table crop via TATR ----
    table_pil = Image.open(tight_image)
    structure = detect_structure(table_pil)
    data_rows = [r for r in structure.rows if not r.is_header]
    n_detected = len(data_rows)
    logger.info(
        "TATR detected %d data rows (%d header), %d columns",
        n_detected,
        len(structure.rows) - n_detected,
        len(structure.columns),
    )

    # The vision pass already excludes reference/control compounds
    # (eFT508, TP-3654, standalone "1", ...), so its label count is the
    # ground truth. Detection may find extra trailing rows (references,
    # footnotes) — truncate off the bottom.
    expected = location.n_rows or len(labels_from_vision)
    if n_detected < expected:
        logger.warning(
            "TATR found %d data rows, expected %d — using detected count",
            n_detected, expected,
        )
        n_rows = n_detected
    else:
        if n_detected > expected:
            logger.info(
                "TATR found %d data rows, truncating to expected %d "
                "(extras are likely reference rows / footnotes)",
                n_detected, expected,
            )
        n_rows = expected
        data_rows = data_rows[:n_rows]

    # Convert TATR row bboxes to (y0, y1) tuples for _row_strip.
    row_bounds: list[tuple[int, int]] = [
        (r.bbox[1], r.bbox[3]) for r in data_rows
    ]

    # Align label list to n_rows. Vision labels should match; pad if not.
    if len(labels_from_vision) >= n_rows:
        labels = labels_from_vision[:n_rows]
    else:
        labels = labels_from_vision + [
            f"row{i}" for i in range(len(labels_from_vision), n_rows)
        ]
    logger.info(
        "pass 1: scaffold=%s cols=%s n_rows=%d labels=%s",
        (scaffold_smi or "")[:60], cols, n_rows, labels,
    )

    # ---- pass 2: per-row vision calls in parallel ----
    rows: list[dict] = [None] * n_rows  # type: ignore[list-item]

    def _one(i: int) -> tuple[int, dict]:
        try:
            strip = _row_strip(tight_image, i, row_bounds[i])
            smis = _extract_row_smiles(strip, labels[i], cols)
            return i, {"label": labels[i], "r_group_smiles": smis}
        except Exception as e:
            logger.exception("row %d (%s) failed", i, labels[i])
            return i, {"label": labels[i], "r_group_smiles": [""] * len(cols),
                       "error": str(e)}

    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for fut in cf.as_completed([ex.submit(_one, i) for i in range(n_rows)]):
            idx, row = fut.result()
            rows[idx] = row

    return {
        "is_sar_table": True,
        "scaffold_name": scaffold_name,
        "scaffold_smiles_with_attachment_points": scaffold_smi,
        "scaffold_notes": scaffold_notes,
        "scaffold_image_path": str(scaffold_image),
        "r_group_columns": cols,
        "rows": rows,
    }


def extract_sar_table_continuation(
    paper: Paper,
    location: TableLocation,
    *,
    max_workers: int = 4,
) -> dict:
    """Pass-2-ONLY extraction for a continuation page of a multi-page
    Markush table. The scaffold + R-group columns are already known
    (read once on the table's first page); this just slices the page's
    table body into rows and reads the per-row R-group cells (OCSR-first,
    vision fallback). NO scaffold / global vision call — that is the
    whole point: it eliminates the 240 s scaffold-vision timeout that
    made every continuation page cost ~4 min for nothing.

    Returns {"rows": [{"label","r_group_smiles"}, ...]} or
    {"rows": []} if TATR finds no table body on the page.
    """
    from PIL import Image

    try:
        _wide_pdf, tight_pdf = _locate_table_bboxes_pdf(
            paper,
            page_num=location.page_num,
            detection_dpi=location.detection_dpi,
            table_index=location.table_index,
            pad_px=location.bbox_pad_px,
            top_pad_px=0,  # continuation page has no scaffold headroom
        )
    except RuntimeError as e:
        logger.info("continuation p%d: no table (%s)", location.page_num, e)
        return {"rows": []}

    tight_image = paper.crop_image(
        location.page_num, bbox=tight_pdf, dpi=location.dpi, tag="tatr_tight",
    )
    structure = detect_structure(Image.open(tight_image))
    data_rows = [r for r in structure.rows if not r.is_header]
    if not data_rows:
        logger.info("continuation p%d: no data rows", location.page_num)
        return {"rows": []}
    row_bounds = [(r.bbox[1], r.bbox[3]) for r in data_rows]
    n_rows = len(row_bounds)
    cols = location.cont_cols or []
    logger.info(
        "continuation p%d: %d rows, reusing cached scaffold + cols=%s",
        location.page_num, n_rows, cols,
    )

    rows: list[dict] = [None] * n_rows  # type: ignore[list-item]

    def _one(i: int) -> tuple[int, dict]:
        # Synthetic label — uniqueness within the patent is all that's
        # needed; the SMILES is the payload. Real per-row compound
        # numbers would need an extra label-column read (skipped: cost).
        lbl = f"p{location.page_num}r{i + 1}"
        try:
            strip = _row_strip(tight_image, i, row_bounds[i])
            smis = _extract_row_smiles(strip, lbl, cols)
            return i, {"label": lbl, "r_group_smiles": smis}
        except Exception as e:
            logger.exception("continuation row %d failed", i)
            return i, {"label": lbl, "r_group_smiles": [""] * len(cols),
                       "error": str(e)}

    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for fut in cf.as_completed([ex.submit(_one, i) for i in range(n_rows)]):
            idx, row = fut.result()
            rows[idx] = row
    return {"rows": rows}


def assemble_smiles(
    scaffold_smiles: str,
    r_groups: dict[str, str],
    labels: list[str],
) -> str | None:
    """Deterministically assemble a molecule from scaffold + R-groups.

    Uses RDKit's molzip to fuse the scaffold's [*:N] dummy atoms with
    matching [*:N] dummy atoms in each R-group fragment.

    Inputs:
        scaffold_smiles: SMILES with [*:1], [*:2] ... attachment points.
        r_groups: dict mapping R-group label → fragment SMILES with
                  matching [*:N] dummy atom (N matches the column index
                  in `labels`).
        labels: ordered list of R-group column names, e.g. ['R1', 'R2'].
                Position 0 corresponds to map number 1, etc.

    Returns canonical SMILES of the assembled molecule, or None on
    any parse / assembly failure.
    """
    from rdkit import Chem

    if not scaffold_smiles:
        return None
    scaffold_smiles = _normalize_attachment_labels(scaffold_smiles)
    scaffold = Chem.MolFromSmiles(scaffold_smiles)
    if scaffold is None:
        logger.warning("scaffold SMILES invalid: %r", scaffold_smiles)
        return None

    combined = scaffold
    for label in labels:
        # Derive the map number from the label name (R1→1, R2→2, R5→5).
        # Falls back to position-based numbering if label isn't "R<digit>".
        m = re.match(r"[Rr](\d+)", label)
        idx = int(m.group(1)) if m else (labels.index(label) + 1)
        r_smi = _normalize_attachment_labels((r_groups.get(label) or "").strip())
        if not r_smi:
            # missing / illegible — leave the dummy atom in place
            continue
        if r_smi == "[H]":
            # Hydrogen substituent: we need the R-group to be "[*:idx][H]"
            # so molzip fuses and leaves an H.
            r_smi = f"[*:{idx}][H]"
        # The fragment must carry a [*:idx] atom for molzip to fuse on.
        # The model sometimes returns [*:1] for every column (treating it
        # as "first column I see") even when the scaffold uses [*:2], [*:3]
        # etc. Remap the fragment's dummy atom to the correct index.
        frag = Chem.MolFromSmiles(r_smi)
        if frag is None:
            logger.warning("r-group SMILES invalid: %s=%r", label, r_smi)
            return None
        # Find dummy atoms in the fragment
        dummies = [a for a in frag.GetAtoms() if a.GetAtomicNum() == 0]
        has_correct = any(a.GetAtomMapNum() == idx for a in dummies)
        if not has_correct:
            if len(dummies) == 1:
                # Remap the single dummy to the correct index
                old_map = dummies[0].GetAtomMapNum()
                rw = Chem.RWMol(frag)
                for a in rw.GetAtoms():
                    if a.GetAtomicNum() == 0:
                        a.SetAtomMapNum(idx)
                frag = rw.GetMol()
                logger.debug(
                    "remapped r-group %s dummy [*:%d] → [*:%d]",
                    label, old_map, idx,
                )
            elif len(dummies) == 0:
                logger.warning(
                    "r-group %s=%r has no dummy atom — cannot attach",
                    label, r_smi,
                )
                return None
            else:
                logger.warning(
                    "r-group %s=%r has %d dummies, none matching [*:%d]",
                    label, r_smi, len(dummies), idx,
                )
                return None
        combined = Chem.CombineMols(combined, frag)

    try:
        zipped = Chem.molzip(combined)
    except Exception as e:
        logger.warning("molzip failed: %s", e)
        return None

    # Drop explicit hydrogens introduced by [*:N][H] substituents so the
    # canonical form matches what the paper draws.
    try:
        zipped = Chem.RemoveHs(zipped)
    except Exception:
        pass

    try:
        canonical = Chem.MolToSmiles(zipped)
    except Exception as e:
        logger.warning("canonicalization failed: %s", e)
        return None
    # Reject unassembled molecules — if molzip left unmatched dummies,
    # the SMILES will contain '.' (disconnected fragments) or '[*'
    if "." in canonical or "[*" in canonical:
        logger.warning("assembly incomplete (unmatched dummies): %s", canonical[:100])
        return None
    return canonical


_ATTACH_RE = re.compile(r"\[\*:(\d+)\]")


def _genus_scaffold(genus) -> tuple[str, list[str]] | None:
    """Pick the Markush generic core captured by MarkushGenusAgent and
    derive its R-group column order.

    `genus` is a MarkushGenusOutput (or None). Returns
    (scaffold_smiles, cols) where cols = ['R1','R2',...] matching the
    [*:N] attachment indices, or None if no usable genus core exists.
    The genus scaffold is the ONLY reliable source of a Markush core
    with [*:N] points — OCR/OCSR cannot produce one (verified).
    """
    if genus is None:
        return None
    defs = getattr(genus, "definitions", None) or []
    best = None
    best_n = 0
    for rec in defs:
        smi = _normalize_attachment_labels(
            (getattr(rec, "scaffold_smiles", None) or "").strip())
        if not smi or "[*:" not in smi:
            continue
        nums = sorted({int(m) for m in _ATTACH_RE.findall(smi)})
        if not nums:
            continue
        ok, _ = _validate_scaffold_smi(smi)
        if not ok:
            continue
        # Prefer the record with the most attachment points; tie-break
        # to claim 1 (the canonical genus), else first seen.
        score = len(nums)
        is_claim1 = str(getattr(rec, "claim_number", "") or "") == "1"
        if score > best_n or (score == best_n and is_claim1 and best is not None
                              and not best[2]):
            best = (smi, nums, is_claim1)
            best_n = score
    if best is None:
        return None
    smi, nums, _ = best
    cols = [f"R{n}" for n in nums]
    return smi, cols


def run_mol_agent(
    paper: Paper,
    dpi: int = 600,
    max_workers: int = 4,
    *,
    restrict_pages: list[int] | None = None,
    table_groups: list[tuple[int, list[int]]] | None = None,
    genus=None,
) -> MolAgentOutput:
    """Extract compounds from SAR tables AND standalone figure drawings.

    Flow:
      1. SAR tables: text heuristic → TATR-driven two-pass extractor →
         scaffold + R-group assembly via RDKit molzip.
      2. Figure compounds: text heuristic for 'Figure N' pages (plus
         pages 1-2 for graphical abstracts) → full-page vision call →
         standalone SMILES with RDKit validation.

    Figure extraction runs on pages NOT already processed as SAR tables,
    so there's no double-counting.
    """
    output = MolAgentOutput()
    if table_groups is not None:
        # Patent multi-page Markush path: pages come from the section
        # index as contiguous table groups; no text heuristic.
        pages = sorted({p for _, ps in table_groups for p in ps
                        if 1 <= p <= paper.n_pages})
        logger.info(
            "MolAgent: %d table group(s), %d total table pages",
            len(table_groups), len(pages),
        )
    elif restrict_pages is not None:
        # Patent path: caller (patents/pipeline) knows the table pages from
        # the section index. Skip the paper-style text heuristic, which is
        # tuned to "Table N + R1/R2 + IC50" and misses patent example tables.
        pages = sorted({p for p in restrict_pages if 1 <= p <= paper.n_pages})
        logger.info(
            "MolAgent: using %d caller-supplied table pages: %s",
            len(pages), pages[:20] + (["..."] if len(pages) > 20 else []),
        )
    else:
        pages = find_sar_table_pages(paper)
        if not pages:
            logger.info("no SAR table pages detected in %s", paper.filename)

    def _emit_scaffold(raw: dict, source: str, page_num: int):
        """Append the ScaffoldRecord + run the scaffold audit. Returns
        (scaffold_smi, cols) or (None, None) if the scaffold is unreadable
        (caller then skips the whole table)."""
        scaffold_smi = raw.get("scaffold_smiles_with_attachment_points") or ""
        if not scaffold_smi:
            logger.error(
                "p%d: scaffold unreadable after retries — skipping table "
                "(%d rows dropped)", page_num, len(raw.get("rows", [])),
            )
            return None, None
        scaffold = ScaffoldRecord(
            source=source,
            scaffold_name=raw.get("scaffold_name"),
            scaffold_smiles=scaffold_smi,
            r_group_labels=list(raw.get("r_group_columns", [])),
            page_num=page_num,
        )
        output.scaffolds.append(scaffold)
        scaffold_image_path = raw.get("scaffold_image_path")
        if scaffold_image_path:
            try:
                from ..audit_scaffolds import verify_scaffold
                v = verify_scaffold(scaffold_smi, Path(scaffold_image_path))
                if v.get("match") is False:
                    issues = list(v.get("tier0_issues") or []) + list(v.get("diff_issues") or [])
                    descr = (f"Scaffold audit flagged {source} on p{page_num}: "
                             + " | ".join(issues))
                    logger.warning("scaffold audit mismatch %s: %s", source, descr[:200])
                    output.flags.append(ReviewFlag(
                        table_name="scaffolds", row_id=None, severity="high",
                        flag_type="mismatch", description=descr,
                        suggested_fix=(
                            "Open the scaffold image and compare substitution "
                            "pattern + wedge bonds to the SMILES. Affects all "
                            "compounds derived from this scaffold."),
                    ))
            except Exception as e:
                logger.exception("verify_scaffold failed on %s p%d: %s",
                                 source, page_num, e)
        return scaffold_smi, list(scaffold.r_group_labels)

    def _assemble_rows(rows, source, scaffold_smi, cols, page_num):
        for row in rows:
            label = (row.get("label") or "").strip()
            if not label:
                continue
            smis = row.get("r_group_smiles", [])
            r_groups = {col: smi for col, smi in zip(cols, smis)}
            canonical = assemble_smiles(scaffold_smi or "", r_groups, cols)
            output.compounds.append(CompoundRecord(
                compound_id=f"{source}-{label}",
                label_raw=label, scaffold_source=source,
                r_groups=r_groups, canonical_smiles=canonical,
                page_num=page_num,
            ))

    genus_core = _genus_scaffold(genus) if table_groups is not None else None

    if genus_core is not None:
        # GENUS path: the Markush core + R-group columns come from
        # MarkushGenusAgent ("Formula (I)" in the description/claims) —
        # the only reliable source of a core WITH [*:N] points (OCR/OCSR
        # cannot produce one). Every table page is Pass-2-only
        # (OCSR-first R-groups) + RDKit molzip. ZERO scaffold-crop vision.
        g_smi, g_cols = genus_core
        logger.info(
            "MolAgent: using genus scaffold %s cols=%s for %d table group(s)",
            g_smi[:70], g_cols, len(table_groups),
        )
        output.scaffolds.append(ScaffoldRecord(
            source="genus", scaffold_name="Markush genus (Formula I)",
            scaffold_smiles=g_smi, r_group_labels=list(g_cols),
            page_num=None,
        ))
        ncols = len(g_cols)
        for tno, grp_pages in table_groups:
            grp_pages = [p for p in grp_pages if 1 <= p <= paper.n_pages]
            for cp in grp_pages:
                loc = TableLocation(page_num=cp, dpi=dpi, cont_cols=g_cols)
                try:
                    cont = extract_sar_table_continuation(
                        paper, loc, max_workers=max_workers)
                except Exception as e:
                    logger.error("genus table t%s p%d failed: %s", tno, cp, e)
                    continue
                # Per-row count guard: only assemble rows whose R-group
                # cell count matches the genus attachment-point count —
                # mis-aligned rows are skipped, never mis-stitched.
                good = [
                    r for r in cont.get("rows", [])
                    if sum(1 for s in r.get("r_group_smiles", []) if s) == ncols
                ]
                if len(good) != len(cont.get("rows", [])):
                    logger.info(
                        "genus t%s p%d: kept %d/%d rows (cell-count guard)",
                        tno, cp, len(good), len(cont.get("rows", [])),
                    )
                _assemble_rows(good, "genus", g_smi, g_cols, cp)
        # genus path fully handles tables; skip the crop-read path
        table_groups = None

    if table_groups is not None:
        # Patent multi-page Markush path: scaffold read ONCE per table on
        # its first page; every continuation page is Pass-2-only (no
        # 240 s scaffold-vision timeout), reusing the cached scaffold+cols.
        for tno, grp_pages in table_groups:
            grp_pages = [p for p in grp_pages if 1 <= p <= paper.n_pages]
            if not grp_pages:
                continue
            source = f"t{tno}"
            scaffold_smi = cols = None
            scaffold_done = False
            # Try the first up-to-2 pages as the scaffold source.
            for si, sp in enumerate(grp_pages[:2]):
                loc = TableLocation(page_num=sp, dpi=dpi)
                try:
                    raw = extract_sar_table_two_pass(
                        paper, loc, max_workers=max_workers)
                except RuntimeError as e:
                    logger.info("table %s p%d: no table (%s)", source, sp, e)
                    continue
                except Exception as e:
                    logger.error("table %s p%d two-pass failed: %s",
                                 source, sp, e)
                    continue
                if not raw.get("is_sar_table"):
                    continue
                scaffold_smi, cols = _emit_scaffold(raw, source, sp)
                if not scaffold_smi:
                    continue
                _assemble_rows(raw.get("rows", []), source,
                               scaffold_smi, cols, sp)
                scaffold_done = True
                cont_start = si + 1
                break
            if not scaffold_done:
                logger.error("table %s: no readable scaffold on first "
                             "pages %s — skipping", source, grp_pages[:2])
                continue
            # Remaining pages → Pass-2-only continuation, reuse scaffold.
            for cp in grp_pages[cont_start:]:
                loc = TableLocation(page_num=cp, dpi=dpi, cont_cols=cols)
                try:
                    cont = extract_sar_table_continuation(
                        paper, loc, max_workers=max_workers)
                except Exception as e:
                    logger.error("table %s continuation p%d failed: %s",
                                 source, cp, e)
                    continue
                _assemble_rows(cont.get("rows", []), source,
                               scaffold_smi, cols, cp)
    else:
        for page_num in pages:
            location = TableLocation(page_num=page_num, dpi=dpi)
            try:
                raw = extract_sar_table_two_pass(
                    paper, location, max_workers=max_workers)
            except RuntimeError as e:
                logger.info("skipping p%d: %s", page_num, e)
                continue
            except Exception as e:
                logger.error("extract_sar_table_two_pass failed on p%d: %s",
                             page_num, e)
                continue
            if not raw.get("is_sar_table"):
                continue
            source = f"t{len(output.scaffolds) + 1}"
            scaffold_smi, cols = _emit_scaffold(raw, source, page_num)
            if not scaffold_smi:
                continue
            _assemble_rows(raw.get("rows", []), source,
                           scaffold_smi, cols, page_num)

    # ---- Figure compounds (standalone structures) ----
    sar_pages = set(pages)
    fig_pages = find_figure_pages(paper)
    # Skip pages already processed as SAR tables
    fig_pages = [p for p in fig_pages if p not in sar_pages]
    fig_counter = 0
    for page_num in fig_pages:
        try:
            fig_compounds = extract_figure_compounds(paper, page_num)
        except Exception as e:
            logger.error("figure extraction failed on p%d: %s", page_num, e)
            continue
        for c in fig_compounds:
            fig_counter += 1
            output.compounds.append(
                CompoundRecord(
                    compound_id=f"fig-{c['name']}",
                    label_raw=c["name"],
                    scaffold_source=None,
                    r_groups={},
                    canonical_smiles=c["smiles"],
                    page_num=page_num,
                    notes=c.get("role"),
                )
            )

    logger.info(
        "MolAgent: %d scaffolds, %d compounds (%d from tables, %d from figures)",
        len(output.scaffolds), len(output.compounds),
        len(output.compounds) - fig_counter, fig_counter,
    )
    return output
