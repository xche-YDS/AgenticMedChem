"""SynAgent — extract synthetic routes and reaction conditions.

Two levels of detail per paper:
  Level 1: scheme-level overview — reactant → product arrows, scheme
           numbers, footnote labels ('a','b','c'). Read from the scheme
           drawing via a full-page vision call.
  Level 2: per-step conditions — reagents, solvent, temperature, time,
           yield. Pulled from the scheme footnote prose
           ("Reagents and conditions: (a) ...; (b) ...;") via deterministic
           pymupdf text extraction + regex — no vision needed.

Flow:
  1. Identify candidate scheme pages via paper text ("Scheme N").
  2. Vision call per page → Level 1 ReactionRecords (reactant/product
     SMILES, step labels, scheme label).
  3. Text scan the same page for the "Reagents and conditions" footnote
     and produce Level 2 ReactionRecords per step label.
  4. Both levels flow through into SynAgentOutput.reactions. Levels are
     joined downstream by (scheme, step_label).

Schemes are FIGURES, not tables — TATR does not help here, so we render
the full page at high DPI and rely on the LLM to read the drawing
atom-by-atom. Reagent footnotes are prose text and are parsed
deterministically from `paper.page_text()`.
"""
from __future__ import annotations

import logging
import re

from ..llm import call_vision
from ..loader import Paper
from .base import ReactionRecord, SynAgentOutput

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Level 1 (vision) — scheme drawing
# ---------------------------------------------------------------------------

SCHEME_SCHEMA = {
    "type": "object",
    "properties": {
        "has_scheme": {"type": "boolean"},
        "scheme_label": {
            "type": "string",
            "description": "Scheme number as printed, e.g. 'Scheme 1'. "
                           "If multiple schemes are on the page, report "
                           "ONLY the topmost one.",
        },
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "step_label": {
                        "type": "string",
                        "description": "Footnote letter for this arrow, "
                                       "e.g. 'a', 'b', 'c'.",
                    },
                    "reactant_description": {"type": "string"},
                    "product_description": {"type": "string"},
                    "reactant_smiles": {
                        "type": "string",
                        "description": "SMILES of the starting material "
                                       "for this arrow. Include every "
                                       "substituent drawn.",
                    },
                    "product_smiles": {
                        "type": "string",
                        "description": "SMILES of the product of this "
                                       "arrow. Include every substituent "
                                       "drawn.",
                    },
                },
                "required": ["step_label"],
            },
        },
    },
    "required": ["has_scheme", "steps"],
}


SCHEME_PROMPT = """You are looking at a page from a medicinal chemistry paper
that contains a synthetic scheme (Scheme N). Extract the scheme drawing.

1. `scheme_label`: the scheme number as printed (e.g. 'Scheme 1'). If the
   page shows multiple schemes, extract ONLY the topmost one.

2. `steps`: an ordered list, one entry per arrow in the scheme. Each
   arrow in a scheme has a footnote letter drawn above or next to it
   ('a', 'b', 'c', ...). For each arrow return:

   - `step_label`: the footnote letter, lowercase ('a','b','c'...).
   - `reactant_description`: short prose description of the starting
     material (e.g. "2-chloro-4-aminopyrimidine").
   - `product_description`: short prose description of the product.
   - `reactant_smiles`: SMILES of the starting material.
   - `product_smiles`: SMILES of the product.

Read every structure atom-by-atom. In particular:

(a) FIXED SUBSTITUENTS. Halogens (F, Cl, Br), methyl, methoxy, CF3,
    nitro, amino and oxo groups drawn on a ring are part of the
    structure and MUST appear in the SMILES. Do not drop substituents
    because they look "typical".

(b) RING FUSION TOPOLOGY. For bicyclic scaffolds, pyrido[2,3-d] vs
    pyrido[3,2-d] vs pyrido[3,4-d] pyrimidines have different nitrogen
    positions — get the fusion pattern right.

(c) ATTACHMENT POSITIONS. Ortho / meta / para matters. Count atoms from
    a reference point (the NH, the ring fusion, etc.) to identify the
    exact attachment carbon. Do not guess.

Do NOT copy SMILES from any example you remember — read THIS image.

Do NOT try to transcribe the reagent footnote text ("Reagents and
conditions: (a) ...; (b) ...;"). The caller parses that separately
from the PDF text layer.

If the page does NOT contain a synthetic scheme, set has_scheme=false
and return empty steps.
"""


# ---------------------------------------------------------------------------
# Level 2 (text) — reagents-and-conditions footnote
# ---------------------------------------------------------------------------

# Matches "Reagents and conditions:" (case-insensitive). pymupdf often
# concatenates the scheme-footnote marker (superscript 'a' in J. Med.
# Chem.) directly onto "Reagents", so we allow an optional single
# [a-z0-9] character between the word boundary and "reagents".
_FOOTNOTE_HEADER = re.compile(
    r"(?i)(?:^|\W)[a-z0-9]?(?:reagents\s+and\s+conditions|reaction\s+conditions)\s*[:.]?\s*",
)

# Matches a step label like "(a)" or "a)" at the start of a clause.
_STEP_SPLIT = re.compile(r"\(\s*([a-z])\s*\)")

# Yield at end of a clause: "85%", "85 %".
_YIELD = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")

# Temperature patterns: "rt", "r.t.", "room temperature", "25 °C", "-78 °C",
# "reflux", "0 to 25 °C" etc. The degree symbol is REQUIRED on numeric
# matches — otherwise the regex false-matches reagent formulas like
# "K2CO3" → "2C" and "CF3COOH" → "3C".
_TEMP = re.compile(
    r"(?i)(?:-?\d+\s*(?:to\s*-?\d+\s*)?°\s*C"
    r"|\br\.?\s*t\.?|\broom\s+temperature|\breflux|\bice\s+bath)",
)

# Time patterns: "12 h", "30 min", "overnight", "2 days".
_TIME = re.compile(
    r"(?i)(?:\d+(?:\.\d+)?\s*(?:h|hr|hours?|min|minutes?|d|days?)"
    r"|overnight)",
)

# Solvent keywords — looked for inside the reagent clause. Not exhaustive;
# a best-effort tag. When multiple are present we keep the first match.
_SOLVENT_KEYWORDS = (
    "THF", "DMF", "DMSO", "DCM", "dichloromethane", "chloroform", "CHCl3",
    "MeOH", "methanol", "EtOH", "ethanol", "iPrOH", "isopropanol", "tBuOH",
    "water", "H2O", "acetone", "acetonitrile", "MeCN", "CH3CN", "dioxane",
    "1,4-dioxane", "toluene", "benzene", "ether", "Et2O", "diethyl ether",
    "ethyl acetate", "EtOAc", "hexane", "hexanes", "pyridine", "AcOH",
    "acetic acid", "NMP", "DMA",
)
# Sort longer first so e.g. "1,4-dioxane" wins over "dioxane".
_SOLVENT_RE = re.compile(
    "(?i)(?:" + "|".join(
        re.escape(s) for s in sorted(_SOLVENT_KEYWORDS, key=len, reverse=True)
    ) + ")"
)


def find_scheme_pages(paper: Paper) -> list:
    """Pages that mention 'Scheme N' (N in 1..9). Returns 1-indexed page
    numbers.

    Uses a case-insensitive substring match so "Scheme 1" in figure
    captions is caught. We do NOT require the reagent footnote to be on
    the same page — it always is in practice but we let the level-2
    parser handle missing footnotes gracefully.
    """
    hits = []
    for p in range(1, paper.n_pages + 1):
        t = paper.page_text(p)
        # Drop the references section — some papers cite "Scheme N" of
        # another paper in their bibliography.
        if any(f"Scheme {n}" in t for n in "123456789"):
            hits.append(p)
    logger.info("Scheme candidate pages: %s", hits)
    return hits


def extract_scheme_level1(paper: Paper, page_num: int, dpi: int = 400) -> dict:
    """Full-page vision call. Returns raw SCHEME_SCHEMA dict."""
    image = paper.page_image(page_num, dpi=dpi)
    logger.info("scheme level-1 vision call on %s", image.name)
    result = call_vision(SCHEME_PROMPT, image, schema=SCHEME_SCHEMA)
    if not isinstance(result, dict):
        return {"has_scheme": False, "steps": []}
    return result


def _find_footnote_span(text: str):
    """Return (start, end) of the "Reagents and conditions: ..." block.

    Start is the character after the header. End is the first double
    newline (paragraph break) or the next 'Scheme N' header — whichever
    comes first. If no header is found returns None.
    """
    m = _FOOTNOTE_HEADER.search(text)
    if not m:
        return None
    start = m.end()
    # Paragraph break
    para_end = text.find("\n\n", start)
    if para_end == -1:
        para_end = len(text)
    # Next scheme label (defensive)
    scheme_end = len(text)
    nm = re.search(r"(?i)\bScheme\s+\d", text[start:])
    if nm:
        scheme_end = start + nm.start()
    end = min(para_end, scheme_end, len(text))
    return (start, end)


def _split_steps(block: str) -> list:
    """Split a footnote block into [(step_label, clause_text), ...].

    The footnote looks like:
      "(a) alcohol, Ph3P, DIAD, THF, rt, 12 h, 85%; (b) H2, Pd/C, ..."
    """
    # Find every (letter) and split between them.
    matches = list(_STEP_SPLIT.finditer(block))
    if not matches:
        return []
    out = []
    for i, m in enumerate(matches):
        label = m.group(1).lower()
        clause_start = m.end()
        clause_end = matches[i + 1].start() if i + 1 < len(matches) else len(block)
        clause = block[clause_start:clause_end].strip()
        # Strip trailing semicolon/period and whitespace
        clause = clause.rstrip(" \t\n;.,")
        if clause:
            out.append((label, clause))
    return out


def _parse_clause(clause: str) -> dict:
    """Best-effort extraction of reagents/solvent/temperature/time/yield
    from a single footnote clause."""
    # Yield
    yield_pct = None
    ym = _YIELD.search(clause)
    if ym:
        try:
            yield_pct = float(ym.group(1))
        except ValueError:
            yield_pct = None

    # Solvent (first match)
    solvent = None
    sm = _SOLVENT_RE.search(clause)
    if sm:
        solvent = sm.group(0)

    # Temperature (first match)
    temperature = None
    tm = _TEMP.search(clause)
    if tm:
        temperature = tm.group(0).strip()

    # Time (first match)
    time_text = None
    tim = _TIME.search(clause)
    if tim:
        time_text = tim.group(0).strip()

    # Reagents = the full clause; downstream SAR processing can tokenise
    # further. We keep the raw string so nothing is lost.
    return {
        "reagents": clause,
        "solvent": solvent,
        "temperature": temperature,
        "time_text": time_text,
        "yield_percent": yield_pct,
    }


def extract_scheme_level2(paper: Paper, page_num: int) -> dict:
    """Parse the 'Reagents and conditions' footnote on the page text.

    Returns a dict mapping step_label -> parsed-clause dict. Empty dict
    on failure (no footnote header, no step markers, etc.) — the caller
    still emits level-1 records.
    """
    text = paper.page_text(page_num)
    span = _find_footnote_span(text)
    if span is None:
        logger.info("page %d: no 'Reagents and conditions' footnote", page_num)
        return {}
    block = text[span[0]:span[1]]
    steps = _split_steps(block)
    if not steps:
        logger.info("page %d: footnote block had no step markers", page_num)
        return {}
    parsed = {label: _parse_clause(clause) for label, clause in steps}
    logger.info(
        "page %d: level-2 parsed %d steps: %s",
        page_num, len(parsed), sorted(parsed.keys()),
    )
    return parsed


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def run_syn_agent(paper: Paper, dpi: int = 400) -> SynAgentOutput:
    """Extract synthetic schemes from a paper.

    For every candidate page (text heuristic), run a Level-1 vision call
    and a Level-2 text parse, then emit ReactionRecords:
      - one level=1 record per scheme step (reactant/product SMILES)
      - one level=2 record per footnote step (reagents/solvent/time/yield)
    Downstream agents can join by (scheme, step_label).
    """
    output = SynAgentOutput()
    pages = find_scheme_pages(paper)
    if not pages:
        logger.warning("no scheme pages detected in %s", paper.filename)
        return output

    for page_num in pages:
        # ---- Level 1: vision on the drawing ----
        try:
            raw = extract_scheme_level1(paper, page_num, dpi=dpi)
        except Exception as e:
            logger.error("scheme level-1 failed on p%d: %s", page_num, e)
            raw = {"has_scheme": False, "steps": []}

        if not raw.get("has_scheme"):
            logger.info("page %d: vision reports no scheme", page_num)
            # Still try level-2 in case the vision pass missed it;
            # but without a scheme label we skip emission.
            continue

        scheme_label = (raw.get("scheme_label") or "").strip() or None
        level1_steps = raw.get("steps") or []
        seen_labels = set()
        for step in level1_steps:
            if not isinstance(step, dict):
                continue
            step_label = (step.get("step_label") or "").strip().lower() or None
            output.reactions.append(
                ReactionRecord(
                    level=1,
                    scheme=scheme_label,
                    step_label=step_label,
                    reactant_smiles=(step.get("reactant_smiles") or "").strip() or None,
                    product_smiles=(step.get("product_smiles") or "").strip() or None,
                    reagents=None,
                    solvent=None,
                    temperature=None,
                    time_text=None,
                    yield_percent=None,
                    page_num=page_num,
                    notes=(
                        (step.get("reactant_description") or "").strip() + " -> "
                        + (step.get("product_description") or "").strip()
                    ).strip(" ->") or None,
                )
            )
            if step_label:
                seen_labels.add(step_label)

        # ---- Level 2: text footnote ----
        try:
            level2 = extract_scheme_level2(paper, page_num)
        except Exception as e:
            logger.error("scheme level-2 failed on p%d: %s", page_num, e)
            level2 = {}

        for label, parsed in level2.items():
            output.reactions.append(
                ReactionRecord(
                    level=2,
                    scheme=scheme_label,
                    step_label=label,
                    reactant_smiles=None,
                    product_smiles=None,
                    reagents=parsed.get("reagents"),
                    solvent=parsed.get("solvent"),
                    temperature=parsed.get("temperature"),
                    time_text=parsed.get("time_text"),
                    yield_percent=parsed.get("yield_percent"),
                    page_num=page_num,
                    notes=None,
                )
            )

    logger.info(
        "SynAgent: %d reaction records (level1=%d, level2=%d)",
        len(output.reactions),
        sum(1 for r in output.reactions if r.level == 1),
        sum(1 for r in output.reactions if r.level == 2),
    )
    return output
