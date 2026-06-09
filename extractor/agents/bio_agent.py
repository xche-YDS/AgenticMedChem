"""BioAgent — extract bioassay readouts and tie them to compound labels.

Flow:
  1. Identify candidate pages via a text heuristic (any 'Table N' mention
     alongside activity keywords like IC50/EC50/Ki/%inhibition).
  2. For each candidate page, use TATR to locate every table bbox,
     render a high-DPI crop, and run ONE vision call per table asking
     for the full list of readouts.
     Activity values are plain text, so a single-pass transcription is
     reliable (unlike SAR tables, which need the two-pass flow).
  3. Return a list of AssayRecords keyed by the RAW compound label as
     printed in the paper. Compound-id resolution happens downstream.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from ..llm import call_vision
from ..loader import Paper
from ..vision.table_detector import detect_tables
from .base import ADMERecord, AssayRecord, BioAgentOutput

logger = logging.getLogger(__name__)


ASSAY_SCHEMA = {
    "type": "object",
    "properties": {
        "page_has_assay_data": {"type": "boolean"},
        "table_caption": {
            "type": "string",
            "description": "Full caption of the table, if visible, verbatim.",
        },
        "readouts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "compound_label": {
                        "type": "string",
                        "description": "Compound label as printed in the row "
                                       "(e.g. '2a', 'eFT508', '1').",
                    },
                    "assay_name": {
                        "type": "string",
                        "description": "Assay name / column header, e.g. "
                                       "'PIM1 enzymatic', 'MV4-11 antiproliferation'.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Target protein / cell line, e.g. 'PIM1', "
                                       "'MNK2', 'MV4-11'. Null if not identifiable.",
                    },
                    "readout_type": {
                        "type": "string",
                        "enum": [
                            "IC50", "EC50", "Ki", "Kd", "%inhibition",
                            "GI50", "CC50", "MIC",
                            "DC50", "Dmax", "kinact", "KI", "kinact/KI",
                            "Kobs", "residence_time",
                            "other",
                        ],
                    },
                    "value": {
                        "type": ["number", "null"],
                        "description": "Numeric value exactly as printed. "
                                       "For '>10' / '<0.1' use the numeric part "
                                       "and put the inequality in conditions. "
                                       "Use null if the cell is blank / 'nd' / 'ND'.",
                    },
                    "unit": {
                        "type": ["string", "null"],
                        "description": "Unit exactly as printed, e.g. 'nM', 'μM', "
                                       "'%', 'μg/mL'. Null if not applicable.",
                    },
                    "concentration": {
                        "type": ["string", "null"],
                        "description": "Test concentration if the assay reports "
                                       "percent inhibition at a fixed dose, "
                                       "e.g. '100 nM'. Null otherwise.",
                    },
                    "conditions": {
                        "type": ["string", "null"],
                        "description": "Other qualifiers: inequality flag "
                                       "('>', '<'), SD/SEM notation, replicate "
                                       "count, or footnote reference. Null if none.",
                    },
                    "assay_type": {
                        "type": ["string", "null"],
                        "description": "One of: 'enzymatic' (cell-free kinase/enzyme "
                                       "assay), 'cell-based' (cellular IC50/GI50/EC50), "
                                       "'binding' (SPR, ITC, FP, TR-FRET binding), "
                                       "'functional' (reporter, phenotypic). "
                                       "Null if not determinable.",
                    },
                    "cell_line": {
                        "type": ["string", "null"],
                        "description": "Cell line used, if this is a cell-based assay. "
                                       "E.g. 'MOLM-13', 'MV4-11', 'HEK293T', 'MCF-7'. "
                                       "Read from the column header, caption, or footnote. "
                                       "Null for enzymatic/binding assays or if unknown.",
                    },
                    "assay_format": {
                        "type": ["string", "null"],
                        "description": "Assay technology/format if stated in the caption "
                                       "or footnote: 'HTRF', 'AlphaScreen', 'TR-FRET', "
                                       "'MTT', 'CellTiter-Glo', 'MTS', 'SRB', 'LANCE', "
                                       "'radioactive', 'fluorescence polarization', etc. "
                                       "Null if not stated.",
                    },
                },
                "required": ["compound_label", "readout_type"],
            },
        },
    },
    "required": ["page_has_assay_data", "readouts"],
}


ASSAY_TABLE_PROMPT = """You are extracting bioassay data from a table in a
medicinal-chemistry paper.

This image is a crop of ONE table (plus its caption if visible above).
The table lists compounds (rows) and one or more activity / assay
columns (e.g. IC50 vs PIM1, IC50 vs MNK2, antiproliferative GI50,
% inhibition at 100 nM, Ki, Kd, MIC, CC50).
For degrader/PROTAC papers, columns may include DC50 and Dmax.
For covalent inhibitor papers, columns may include kinact, KI,
kinact/KI, Kobs, or residence time.

Extract EVERY numeric readout in the table body. Rules:

1. Emit ONE `readouts` entry per (compound row, activity column) pair.
   If a table has 15 compound rows and 4 activity columns, you should
   return up to 60 entries.

2. `compound_label` is the label exactly as printed in the leftmost
   compound column (e.g. '2a', '2m', 'eFT508', '1'). Include reference
   / control compounds as well — do not filter them out.

3. `assay_name` should be the column header verbatim or a short form
   (e.g. 'PIM1 IC50', 'MV4-11 GI50', 'MNK2 IC50').

4. `target` is the specific protein or cell line the column measures.
   Use the caption and column header together to identify it. If a
   column header just says "IC50 (nM)" and the caption says "PIM1
   kinase inhibition", set target='PIM1'. Use null if genuinely
   ambiguous.

5. `readout_type` MUST be one of the allowed enum values:
   - Standard potency: IC50, EC50, Ki, Kd, %inhibition, GI50, CC50, MIC
   - Degrader/PROTAC: DC50 (half-maximal degradation concentration),
     Dmax (maximum % degradation)
   - Covalent inhibitor: kinact (inactivation rate constant, min⁻¹),
     KI (inhibitor concentration at half-maximal kinact),
     kinact/KI (covalent efficiency, M⁻¹s⁻¹ or M⁻¹min⁻¹),
     Kobs (observed pseudo-first-order rate)
   - residence_time (target residence time, often from washout or
     jump-dilution assays)
   Use 'other' only if none fit.

6. `value` is the numeric part. For '>10000' return value=10000 and
   conditions='>'. For '<0.5' return value=0.5 and conditions='<'.
   For blank cells, 'nd', 'ND', 'n.d.', '-', return value=null. Do NOT
   invent values.

7. `unit` is the unit exactly as printed in the column header or cell:
   'nM', 'μM', 'uM', '%', 'μg/mL', etc. If the column has no units
   (e.g. a pure ratio), return null.

8. `concentration` is populated only for % inhibition columns where
   the header specifies a fixed test dose (e.g. '% inhibition at
   100 nM' → concentration='100 nM'). Null otherwise.

9. If the crop is NOT an activity table (e.g. it's a physchem table,
   synthesis yield table, or figure), set page_has_assay_data=false
   and return readouts=[].

10. `assay_type`: classify each readout as 'enzymatic' (cell-free
   kinase/enzyme/protein assay), 'cell-based' (cellular IC50, GI50,
   antiproliferation, viability), 'binding' (SPR, ITC, FP, TR-FRET
   binding affinity), or 'functional' (reporter gene, phenotypic).
   Use the caption, column header, and table context together. If a
   table caption says "Enzymatic IC50" the whole table is enzymatic.
   If the readout is GI50 or antiproliferation, it is cell-based.
   Null only if genuinely ambiguous.

11. `cell_line`: for cell-based assays, the cell line used (e.g.
   'MOLM-13', 'MV4-11', 'HEK293T'). Read from the column header
   (often the header IS the cell line name), caption, or footnote.
   Null for enzymatic/binding assays or if not stated.

12. `assay_format`: the assay technology if stated anywhere in the
   caption or footnote — 'HTRF', 'AlphaScreen', 'TR-FRET', 'MTT',
   'CellTiter-Glo', 'MTS', 'SRB', 'LANCE', 'radioactive', etc.
   Null if the paper does not state the format in this table.

IMPORTANT: Only extract EXPERIMENTAL data. Do NOT extract computational
modeling results such as:
- FEP/FEP+ predicted ΔΔG or predicted IC50
- Docking scores (Glide, AutoDock, GOLD, Vina, ChemScore)
- MM-GBSA/MM-PBSA binding energies
- QSAR/ML-predicted values
- Any column labeled "predicted", "calculated", "FEP", or "docking"
If a table mixes experimental and computational columns, only extract
the experimental ones.

Read every row. Do not summarize or truncate. Preserve units.
"""


ADME_SCHEMA = {
    "type": "object",
    "properties": {
        "page_has_adme_data": {"type": "boolean"},
        "table_caption": {
            "type": "string",
            "description": "Full caption of the table, if visible, verbatim.",
        },
        "properties": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "compound_label": {
                        "type": "string",
                        "description": "Compound label as printed in the row "
                                       "(e.g. '2a', '15', 'eFT508').",
                    },
                    "property_name": {
                        "type": "string",
                        "description": "ADME/PK property name. Use the column header "
                                       "verbatim or a standardised short form, e.g. "
                                       "'HLM CLint', 'Caco-2 Papp A→B', 'PPB', "
                                       "'kinetic solubility', 'hERG IC50', "
                                       "'CYP3A4 IC50', 'Cmax', 'AUC0-inf', "
                                       "'t1/2', 'Cl', 'Vss', 'F%', 'LogD pH7.4'.",
                    },
                    "value": {
                        "type": ["number", "null"],
                        "description": "Numeric value. For '>10' use 10 and put '>' "
                                       "in conditions. Null if 'nd'/'ND'/blank.",
                    },
                    "unit": {
                        "type": ["string", "null"],
                        "description": "Unit as printed: 'min', 'nm/s', '%', 'μM', "
                                       "'mL/min/kg', 'ng/mL', 'h', 'L/kg', etc.",
                    },
                    "species_or_system": {
                        "type": ["string", "null"],
                        "description": "Species or in-vitro system: 'human', 'rat', "
                                       "'mouse', 'dog', 'HLM', 'RLM', 'MLM', "
                                       "'Caco-2', 'MDCK', 'PAMPA'. Null if unclear.",
                    },
                    "route": {
                        "type": ["string", "null"],
                        "description": "Administration route for in-vivo PK: "
                                       "'po', 'iv', 'ip', 'sc'. Null for in-vitro.",
                    },
                    "dose": {
                        "type": ["string", "null"],
                        "description": "Dose for in-vivo PK: '10 mg/kg', '1 mpk'. "
                                       "Null for in-vitro assays.",
                    },
                    "conditions": {
                        "type": ["string", "null"],
                        "description": "Inequality flags ('>', '<'), SD/SEM, "
                                       "footnote refs, or other qualifiers.",
                    },
                },
                "required": ["compound_label", "property_name"],
            },
        },
    },
    "required": ["page_has_adme_data", "properties"],
}


ADME_TABLE_PROMPT = """You are extracting ADME, physicochemical, and pharmacokinetic
(PK) data from a table in a medicinal-chemistry paper.

This image is a crop of ONE table (plus its caption if visible).
The table contains ADME/PK data — NOT primary target activity (IC50/EC50/Ki).

Common property types to expect (non-exhaustive):
  - In-vitro ADME: microsomal stability (CLint, t1/2, % remaining),
    Caco-2 permeability (Papp A→B, efflux ratio), PAMPA/MDCK,
    plasma protein binding (PPB, fu), metabolic stability (hepatocytes),
    CYP inhibition (IC50 vs 3A4/2D6/2C9/1A2/2C19),
    hERG inhibition (IC50 or % inhibition)
  - Physicochemical: kinetic/thermodynamic solubility, LogD, LogP, pKa,
    PSA, MW (only if alongside ADME data)
  - In-vivo PK: Cmax, Tmax, AUC (AUC0-t, AUC0-inf), t1/2, CL (clearance),
    Vd/Vss, F% (oral bioavailability), MRT

Extract EVERY numeric value in the table body. Rules:

1. Emit ONE entry per (compound row, property column) pair.

2. `compound_label` is the label exactly as printed (e.g. '2a', '15').

3. `property_name` should combine the column header with any relevant
   context from the caption (e.g. if caption says "rat PK" and column
   says "t1/2 (h)", use "t1/2").

4. `species_or_system`: identify from the caption, column header, or
   table footnotes. 'HLM' = human liver microsomes, 'RLM' = rat,
   'MLM' = mouse. For Caco-2/MDCK/PAMPA use those names.

5. For in-vivo PK tables: extract route (po/iv/ip) and dose from the
   caption or table header.

6. `value`: numeric part only. Use conditions for inequalities.
   Null for blank/nd/ND cells.

7. If the crop is NOT an ADME/PK/physicochemical table (e.g. it is a
   target activity table with IC50/EC50/Ki), set page_has_adme_data=false
   and return properties=[].

IMPORTANT: Only extract EXPERIMENTAL measurements. Do NOT extract
computational predictions such as calculated LogP/cLogP/PSA from
software (unless they appear alongside experimental data in a mixed
table — in that case, mark them with "calculated" in the property_name).
Skip any FEP, docking, or MM-GBSA derived values entirely.

Read every row. Do not summarize or truncate. Preserve units.
"""


@dataclass
class AssayTableLocation:
    """Where to find an assay table on a page. TATR auto-detects the bbox.

    `bbox_pad_px` is padding at the detection DPI. `top_pad_px` extends
    the crop upward so the table caption (usually sits above the table
    in medchem papers) is visible to the vision model — the caption is
    how we identify the target protein.
    """
    page_num: int
    dpi: int = 400
    detection_dpi: int = 200
    table_index: int = 0
    bbox_pad_px: int = 40
    top_pad_px: int = 180


# Chinese-language patent tokens. CN patents write "表1"/"表 1" (never
# the word "table"), and activity terms in Chinese. Without these, the
# English-only heuristic flags ZERO candidate pages on CN patents.
_CJK_TABLE_RE = re.compile(r"表\s*[0-9０-９]")
_CJK_ASSAY_KW = (
    "抑制",          # inhibition
    "抑制率",        # inhibition rate
    "活性",          # activity
    "半数抑制",      # half-maximal inhibition (IC50)
    "半抑制浓度",    # IC50
    "测定",          # assay / determination
    "亲和",          # affinity (Kd/Ki)
    "降解",          # degradation (DC50/Dmax / glue)
    "酶活",          # enzyme activity
    "实施例",        # example (CN patents tabulate data under 实施例)
)


def _has_table_header(t_lower: str, raw: str) -> bool:
    """True if the page has an EN 'Table N' or a CN '表N' header."""
    if "table" in t_lower and any(f"table {n}" in t_lower for n in "123456789"):
        return True
    return _CJK_TABLE_RE.search(raw) is not None


def find_assay_pages(paper: Paper) -> list[int]:
    """Scan paper text for pages that likely contain activity tables.

    Heuristic: pages containing activity keywords (IC50/EC50/Ki/Kd/
    %inhibition/GI50/CC50/MIC, or Chinese equivalents) alongside a
    'Table N' / '表N' header. Returns 1-indexed page numbers.
    """
    keywords = (
        "ic50", "ec50", " ki ", " kd ", "%inhibition", "% inhibition",
        "inhibition (%)", "gi50", "cc50", " mic ", "antiproliferat",
        "enzymatic", "kinase inhib",
        "dc50", "dmax", "degradat",
        "kinact", "kinact/ki", "covalent", "kobs", "residence time",
    )
    hits: list[int] = []
    for p in range(1, paper.n_pages + 1):
        raw = paper.page_text(p)
        t = raw.lower()
        has_activity = any(k in t for k in keywords) or any(
            k in raw for k in _CJK_ASSAY_KW
        )
        if _has_table_header(t, raw) and has_activity:
            hits.append(p)
    logger.info("assay-table candidate pages: %s", hits)
    return hits


def find_adme_pages(paper: Paper) -> list[int]:
    """Scan paper text for pages that likely contain ADME/PK tables.

    Looks for Table N alongside ADME/PK keywords. Excludes pages already
    flagged as assay pages (those are handled separately).
    """
    keywords = (
        "microsom", "clint", "clearance", "half-life", "t1/2",
        "caco-2", "caco2", "papp", "permeab", "efflux",
        "solubil", "logd", "logp", "log d", "log p",
        "herg", "cyp", "cyp3a4", "cyp2d6", "cyp2c9", "cyp1a2",
        "ppb", "protein binding", "plasma binding", "fu ",
        "bioavailab", "oral avail", "f%", "f (%)",
        "pampa", "mdck",
        "cmax", "auc", "tmax", " vd ", " vss ",
        "pharmacokinetic", "pk param", "pk profile",
        "in vivo", "in-vivo",
        "hepatocyte", "metabolic stab",
    )
    cjk_adme = ("药代", "代谢稳定", "肝微粒体", "渗透", "溶解度",
                "血浆蛋白", "半衰期", "清除率", "生物利用度")
    hits: list[int] = []
    for p in range(1, paper.n_pages + 1):
        raw = paper.page_text(p)
        t = raw.lower()
        has_adme = any(k in t for k in keywords) or any(k in raw for k in cjk_adme)
        if _has_table_header(t, raw) and has_adme:
            hits.append(p)
    logger.info("ADME-table candidate pages: %s", hits)
    return hits


def _locate_assay_table_bbox_pdf(
    paper: Paper,
    page_num: int,
    detection_dpi: int,
    table_index: int,
    pad_px: int,
    top_pad_px: int,
) -> tuple[float, float, float, float]:
    """Run TATR on the rendered page and return ONE table's PDF-point bbox.

    Mirrors mol_agent._locate_table_bboxes_pdf but returns a single wide
    bbox (extra headroom for the caption) for the requested table_index.
    Raises RuntimeError if TATR found no tables on the page.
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

    wx0 = max(0, x0 - pad_px)
    wy0 = max(0, y0 - top_pad_px)
    wx1 = min(w, x1 + pad_px)
    wy1 = min(h, y1 + pad_px)

    scale = 72.0 / detection_dpi
    bbox_pdf = (wx0 * scale, wy0 * scale, wx1 * scale, wy1 * scale)
    logger.info(
        "TATR assay table %d/%d p%d score=%.3f bbox_px=%s",
        table_index, len(tables), page_num, tb.score, (wx0, wy0, wx1, wy1),
    )
    return bbox_pdf  # type: ignore[return-value]


def _count_tables_on_page(
    paper: Paper,
    page_num: int,
    detection_dpi: int,
) -> int:
    """Return the number of TATR-detected tables on `page_num`, or 0."""
    from PIL import Image
    try:
        page_img = Image.open(paper.page_image(page_num, dpi=detection_dpi))
    except Exception:
        return 0
    return len(detect_tables(page_img))


def extract_assay_table(
    paper: Paper,
    location: AssayTableLocation,
) -> dict:
    """Single-table extraction: TATR locate → high-DPI crop → one vision call."""
    bbox_pdf = _locate_assay_table_bbox_pdf(
        paper,
        page_num=location.page_num,
        detection_dpi=location.detection_dpi,
        table_index=location.table_index,
        pad_px=location.bbox_pad_px,
        top_pad_px=location.top_pad_px,
    )
    crop = paper.crop_image(
        location.page_num,
        bbox=bbox_pdf,
        dpi=location.dpi,
        tag=f"assay_t{location.table_index}",
    )
    logger.info("assay extract: vision call on %s", crop.name)
    result = call_vision(ASSAY_TABLE_PROMPT, crop, schema=ASSAY_SCHEMA)
    if not isinstance(result, dict):
        return {"page_has_assay_data": False, "readouts": []}
    return result


def extract_adme_table(
    paper: Paper,
    location: AssayTableLocation,
) -> dict:
    """Single-table ADME extraction: TATR locate → high-DPI crop → vision call."""
    bbox_pdf = _locate_assay_table_bbox_pdf(
        paper,
        page_num=location.page_num,
        detection_dpi=location.detection_dpi,
        table_index=location.table_index,
        pad_px=location.bbox_pad_px,
        top_pad_px=location.top_pad_px,
    )
    crop = paper.crop_image(
        location.page_num,
        bbox=bbox_pdf,
        dpi=location.dpi,
        tag=f"adme_t{location.table_index}",
    )
    logger.info("ADME extract: vision call on %s", crop.name)
    result = call_vision(ADME_TABLE_PROMPT, crop, schema=ADME_SCHEMA)
    if not isinstance(result, dict):
        return {"page_has_adme_data": False, "properties": []}
    return result


def _to_float(v) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Post-processing: reclassify pharmacology entries that landed in ADME
# ---------------------------------------------------------------------------

# Safety/ADME endpoints that should stay in adme_properties even though
# their property_name contains IC50/EC50.
_SAFETY_PREFIXES = ("herg", "hnav", "nav1", "cyp", "pxr")


def _is_safety_endpoint(prop_name: str) -> bool:
    lower = prop_name.lower()
    return any(lower.startswith(p) for p in _SAFETY_PREFIXES)


def _extract_readout_type(prop_name: str) -> str:
    lower = prop_name.lower()
    for rt in ("ic50", "ec50", "gi50", "cl50", "dc50", "dmax"):
        if rt in lower:
            return rt.upper()
    for rt in ("ki", "kd"):
        if f" {rt}" in lower or lower.startswith(rt):
            return rt.capitalize()
    return "other"


def _extract_target(prop_name: str) -> str | None:
    """Try to split 'TARGET readout_type' → target."""
    for suffix in (" IC50", " EC50", " GI50", " CL50", " Ki", " Kd",
                    " DC50", " Dmax", " pS935 IC50"):
        if prop_name.endswith(suffix):
            target = prop_name[: -len(suffix)].strip()
            return target if target else None
    return None


def _reclassify_adme_to_assays(output: BioAgentOutput) -> int:
    """Move primary pharmacology entries from adme → assays. Returns count moved."""
    keep: list[ADMERecord] = []
    moved = 0
    for ad in output.adme:
        lower = ad.property_name.lower()
        has_potency = any(
            rt in lower
            for rt in ("ic50", "ec50", "gi50", "cl50", "ki ", "kd ")
        )
        is_classification = "multiflow" in lower or "classification" in lower
        if is_classification:
            # Non-numeric classification — drop entirely
            continue
        if has_potency and not _is_safety_endpoint(ad.property_name):
            output.assays.append(
                AssayRecord(
                    compound_id=ad.compound_id,
                    assay_name=ad.property_name,
                    target=_extract_target(ad.property_name),
                    readout_type=_extract_readout_type(ad.property_name),
                    value=ad.value,
                    unit=ad.unit,
                    concentration=None,
                    conditions=ad.conditions,
                    page_num=ad.page_num,
                )
            )
            moved += 1
        else:
            keep.append(ad)
    output.adme = keep
    return moved


# Computational modeling keywords — these are predictions, not experimental data.
_COMPUTATIONAL_KEYWORDS = (
    "fep", "fep+", "ΔΔg", "ddg", "docking", "dock", "glide",
    "mmgbsa", "mm-gbsa", "mm/gbsa", "mm-pbsa", "mm/pbsa",
    "predicted", "pred.", "calc.", "calculated",
    "autodock", "vina", "gold score", "chemscore",
    "binding energy", "ΔG_bind", "dg_bind",
    "md simulation", "molecular dynamics",
    "homology model", "pharmacophore score",
    "qsar", "qspr", "ml predicted", "ai predicted",
)


def _is_computational(name: str, notes: str | None = None) -> bool:
    """Return True if the assay/property name indicates computational results."""
    text = (name + " " + (notes or "")).lower()
    return any(kw in text for kw in _COMPUTATIONAL_KEYWORDS)


def _drop_computational(output: BioAgentOutput) -> tuple[int, int]:
    """Remove computational modeling results from assays and ADME.
    Returns (n_assays_dropped, n_adme_dropped).
    """
    orig_assays = len(output.assays)
    output.assays = [
        a for a in output.assays
        if not _is_computational(a.assay_name or "", a.notes)
    ]
    orig_adme = len(output.adme)
    output.adme = [
        a for a in output.adme
        if not _is_computational(a.property_name, a.notes)
    ]
    return orig_assays - len(output.assays), orig_adme - len(output.adme)


def run_bio_agent(paper: Paper, dpi: int = 400) -> BioAgentOutput:
    """Extract AssayRecords from every activity table in the paper.

    Flow:
      1. Text heuristic flags candidate pages (Table N + activity keyword).
      2. For each candidate page, TATR finds all table bboxes.
      3. For each detected table on the page, ONE vision call extracts
         the full grid of readouts.
      4. Results are flattened into AssayRecords with page_num populated.

    Compound-id resolution (mapping '2a' → 't1-2a') happens downstream.
    """
    output = BioAgentOutput()
    pages = find_assay_pages(paper)
    if not pages:
        logger.warning("no assay candidate pages in %s", paper.filename)
        return output

    for page_num in pages:
        n_tables = _count_tables_on_page(paper, page_num, detection_dpi=200)
        if n_tables == 0:
            logger.info("skipping p%d: TATR found no tables", page_num)
            continue
        logger.info("p%d: TATR found %d table(s)", page_num, n_tables)
        for t_idx in range(n_tables):
            location = AssayTableLocation(
                page_num=page_num,
                dpi=dpi,
                table_index=t_idx,
            )
            try:
                raw = extract_assay_table(paper, location)
            except RuntimeError as e:
                logger.info("skipping p%d table %d: %s", page_num, t_idx, e)
                continue
            except Exception as e:
                logger.error(
                    "extract_assay_table failed p%d table %d: %s",
                    page_num, t_idx, e,
                )
                continue
            if not raw.get("page_has_assay_data"):
                logger.info(
                    "p%d table %d: not an assay table", page_num, t_idx,
                )
                continue

            for r in raw.get("readouts", []):
                label = (r.get("compound_label") or "").strip()
                if not label:
                    continue
                output.assays.append(
                    AssayRecord(
                        compound_id=label,  # raw label; resolver will promote
                        assay_name=r.get("assay_name") or None,
                        target=r.get("target") or None,
                        readout_type=r.get("readout_type") or None,
                        value=_to_float(r.get("value")),
                        unit=r.get("unit") or None,
                        concentration=r.get("concentration") or None,
                        conditions=r.get("conditions") or None,
                        assay_type=r.get("assay_type") or None,
                        cell_line=r.get("cell_line") or None,
                        assay_format=r.get("assay_format") or None,
                        page_num=page_num,
                    )
                )

    logger.info(
        "BioAgent: %d assay records from %d candidate pages",
        len(output.assays), len(pages),
    )

    # --- ADME / PK extraction ---
    adme_pages = find_adme_pages(paper)
    # Remove pages already processed as assay pages to avoid double-calls
    adme_only = [p for p in adme_pages if p not in set(pages)]
    # Also scan assay pages — some tables on an assay page may be ADME
    adme_all = list(dict.fromkeys(adme_only + [p for p in adme_pages if p in set(pages)]))

    for page_num in adme_all:
        n_tables = _count_tables_on_page(paper, page_num, detection_dpi=200)
        if n_tables == 0:
            continue
        for t_idx in range(n_tables):
            location = AssayTableLocation(
                page_num=page_num,
                dpi=dpi,
                table_index=t_idx,
            )
            try:
                raw = extract_adme_table(paper, location)
            except RuntimeError as e:
                logger.info("ADME skip p%d table %d: %s", page_num, t_idx, e)
                continue
            except Exception as e:
                logger.error("extract_adme_table failed p%d table %d: %s", page_num, t_idx, e)
                continue
            if not raw.get("page_has_adme_data"):
                continue

            for r in raw.get("properties", []):
                label = (r.get("compound_label") or "").strip()
                prop = (r.get("property_name") or "").strip()
                if not label or not prop:
                    continue
                output.adme.append(
                    ADMERecord(
                        compound_id=label,
                        property_name=prop,
                        value=_to_float(r.get("value")),
                        unit=r.get("unit") or None,
                        species_or_system=r.get("species_or_system") or None,
                        route=r.get("route") or None,
                        dose=r.get("dose") or None,
                        conditions=r.get("conditions") or None,
                        page_num=page_num,
                    )
                )

    logger.info(
        "BioAgent: %d ADME records from %d candidate pages",
        len(output.adme), len(adme_all),
    )

    # Reclassify pharmacology entries that landed in ADME
    n_moved = _reclassify_adme_to_assays(output)
    if n_moved:
        logger.info(
            "BioAgent: reclassified %d pharmacology entries from ADME → assays",
            n_moved,
        )

    # Drop computational modeling results (FEP, docking, etc.)
    n_comp_assay, n_comp_adme = _drop_computational(output)
    if n_comp_assay or n_comp_adme:
        logger.info(
            "BioAgent: dropped %d computational assays, %d computational ADME",
            n_comp_assay, n_comp_adme,
        )

    return output
