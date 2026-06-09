"""SARAgent — extracts structure-activity relationship insights.

Runs AFTER Mol/Bio/Syn. For each paper:
  1. Generate matched molecular pairs: same scaffold, differ at 1-2 R-groups
  2. Attach activity deltas from assay data
  3. LLM text call on paper discussion → extract authors' SAR rationale
  4. Emit SARNoteRecord entries for training molecular design reasoning

target_context labels:
  'true'  — change motivated by target protein interaction (pocket shape,
            H-bond, hydrophobic contact, pi-stacking)
  'false' — change addresses ADME, solubility, metabolic stability,
            selectivity vs off-targets
  'mixed' — paper discusses both
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict

from ..llm import call_text
from ..loader import Paper
from .base import (
    AssayRecord,
    BioAgentOutput,
    CompoundRecord,
    MolAgentOutput,
    SARAgentOutput,
    SARNoteRecord,
    SynAgentOutput,
)

logger = logging.getLogger(__name__)

# Max pairs to include in a single prompt — keeps token count manageable.
# Prioritised by: (1) has matching assay data, (2) single R-group diff.
MAX_PAIRS = 60

# ---------------------------------------------------------------------------
# Schema for LLM SAR extraction
# ---------------------------------------------------------------------------

SAR_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "sar_notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "from_compound_id": {"type": "string"},
                    "to_compound_id": {"type": "string"},
                    "change_description": {
                        "type": "string",
                        "description": (
                            "Concise structural change, e.g. "
                            "'isopropoxy -> cyclohexylmethoxy at R1'"
                        ),
                    },
                    "effect": {
                        "type": "string",
                        "description": (
                            "Activity change with numbers, e.g. "
                            "'Mnk1 IC50 230->45 nM (5.1x improvement)'"
                        ),
                    },
                    "target_context": {
                        "type": "string",
                        "enum": ["true", "false", "mixed"],
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Authors' stated reason from the paper text",
                    },
                    "evidence_page": {"type": "integer"},
                },
                "required": [
                    "from_compound_id",
                    "to_compound_id",
                    "change_description",
                    "effect",
                    "target_context",
                    "rationale",
                ],
            },
        },
    },
    "required": ["sar_notes"],
}


# ---------------------------------------------------------------------------
# Compound pair generation
# ---------------------------------------------------------------------------

def _r_group_diff_count(a: CompoundRecord, b: CompoundRecord) -> int:
    """Count R-group positions that differ between two compounds."""
    all_keys = set(a.r_groups.keys()) | set(b.r_groups.keys())
    return sum(1 for k in all_keys if a.r_groups.get(k) != b.r_groups.get(k))


def _build_pairs(
    compounds: list[CompoundRecord],
    assay_map: dict[str, list[AssayRecord]],
) -> list[tuple[CompoundRecord, CompoundRecord, int]]:
    """Generate compound pairs: same scaffold, differ at 1-2 R-groups.

    Returns (compound_a, compound_b, n_diff_r_groups), sorted so that
    pairs with matching assay data and fewer R-group diffs come first.
    """
    by_scaffold: dict[str, list[CompoundRecord]] = defaultdict(list)
    for c in compounds:
        if c.scaffold_source and c.r_groups:
            by_scaffold[c.scaffold_source].append(c)

    raw: list[tuple[CompoundRecord, CompoundRecord, int, bool]] = []
    for source, group in by_scaffold.items():
        for i, a in enumerate(group):
            for b in group[i + 1 :]:
                n_diff = _r_group_diff_count(a, b)
                if 1 <= n_diff <= 2:
                    has_assay = bool(
                        assay_map.get(a.compound_id) and assay_map.get(b.compound_id)
                    )
                    raw.append((a, b, n_diff, has_assay))

    # Sort: assay-backed first, then by fewer diffs
    raw.sort(key=lambda t: (not t[3], t[2]))

    pairs = [(a, b, nd) for a, b, nd, _ in raw[:MAX_PAIRS]]
    logger.info(
        "generated %d compound pairs from %d compounds (%d had assay data)",
        len(pairs),
        len(compounds),
        sum(1 for _, _, _, has in raw if has),
    )
    return pairs


# ---------------------------------------------------------------------------
# Activity context builder
# ---------------------------------------------------------------------------

def _assay_lookup(
    assays: list[AssayRecord],
    compounds: list[CompoundRecord],
) -> dict[str, list[AssayRecord]]:
    """Index assays by MolAgent compound_id.

    BioAgent stores raw labels ('2a', '1', '10') while MolAgent uses
    prefixed IDs ('t1-2a', 't1-1a'). We build multiple label→cid maps:
      - exact label_raw match: '2a' → 't1-2a'
      - stripped label match: '1' can match label_raw '1a' if '1' has
        no exact match (handles BioAgent '1' vs MolAgent label_raw '1a')
    """
    label_to_cid: dict[str, str] = {}
    for c in compounds:
        if c.label_raw:
            label_to_cid[c.label_raw] = c.compound_id

    mol_cids = {c.compound_id for c in compounds}

    by_cid: dict[str, list[AssayRecord]] = defaultdict(list)
    for a in assays:
        if a.compound_id in mol_cids:
            by_cid[a.compound_id].append(a)
        elif a.compound_id in label_to_cid:
            by_cid[label_to_cid[a.compound_id]].append(a)
        else:
            # Fuzzy: BioAgent '1' might match label_raw '1a' (first match)
            for c in compounds:
                if c.label_raw and c.label_raw.startswith(a.compound_id):
                    by_cid[c.compound_id].append(a)
                    break
            else:
                by_cid[a.compound_id].append(a)
    return by_cid


def _format_pair_context(
    a: CompoundRecord,
    b: CompoundRecord,
    assay_map: dict[str, list[AssayRecord]],
) -> str:
    """Format one compound pair as context for the SAR prompt.

    Uses label_raw (paper-facing labels like '2a') so the model can
    match pairs to the paper's SAR discussion. Shows R-group SMILES
    diffs rather than full-molecule SMILES, since molzip failures leave
    broken fragment SMILES that confuse the model.
    """
    # Structural diff — show R-group SMILES changes (strip [*:N] prefix)
    all_keys = sorted(set(a.r_groups.keys()) | set(b.r_groups.keys()))
    diffs = []
    for k in all_keys:
        va = a.r_groups.get(k, "\u2014")
        vb = b.r_groups.get(k, "\u2014")
        if va != vb:
            # Strip attachment-point prefix for readability
            va_clean = re.sub(r"\[\*:\d+\]", "", va)
            vb_clean = re.sub(r"\[\*:\d+\]", "", vb)
            diffs.append(f"  {k}: {va_clean} -> {vb_clean}")
    diff_text = "\n".join(diffs)

    # Activity comparison — match by (assay_name, target, readout_type)
    assays_a = assay_map.get(a.compound_id, [])
    assays_b = assay_map.get(b.compound_id, [])

    b_by_key: dict[tuple, AssayRecord] = {}
    for ar in assays_b:
        b_by_key[(ar.assay_name, ar.target, ar.readout_type)] = ar

    activity_lines: list[str] = []
    for ar_a in assays_a:
        key = (ar_a.assay_name, ar_a.target, ar_a.readout_type)
        ar_b = b_by_key.get(key)
        if ar_b and ar_a.value is not None and ar_b.value is not None:
            unit = ar_a.unit or ""
            fold = ""
            if ar_a.value > 0 and ar_b.value > 0:
                ratio = ar_a.value / ar_b.value
                if ratio > 1:
                    fold = f" ({ratio:.1f}x improvement)"
                elif ratio < 1:
                    fold = f" ({1 / ratio:.1f}x worse)"
            label = ar_a.assay_name or ar_a.target or "assay"
            rt = ar_a.readout_type or ""
            activity_lines.append(
                f"  {label} {rt}: {ar_a.value} -> {ar_b.value} {unit}{fold}"
            )

    if not activity_lines:
        # No matched pairs — list raw data for both
        for label_raw, ars in [(a.label_raw, assays_a), (b.label_raw, assays_b)]:
            for ar in ars:
                if ar.value is not None:
                    label = ar.assay_name or ar.target or "assay"
                    activity_lines.append(
                        f"  {label_raw} {label} {ar.readout_type}: {ar.value} {ar.unit or ''}"
                    )

    activity_text = "\n".join(activity_lines) if activity_lines else "  (no assay data)"

    # Use label_raw for the model — that's what the paper text uses.
    # Only show canonical_smiles if it's a real molecule (no [*:N] fragments).
    smi_a = a.canonical_smiles if a.canonical_smiles and "[*:" not in a.canonical_smiles else None
    smi_b = b.canonical_smiles if b.canonical_smiles and "[*:" not in b.canonical_smiles else None

    return (
        f"Pair: {a.compound_id} -> {b.compound_id}\n"
        f"  compound {a.label_raw}"
        + (f"  SMILES: {smi_a}" if smi_a else "") + "\n"
        f"  compound {b.label_raw}"
        + (f"  SMILES: {smi_b}" if smi_b else "") + "\n"
        f"R-group changes:\n{diff_text}\n"
        f"Activity:\n{activity_text}"
    )


# ---------------------------------------------------------------------------
# SAR prompt
# ---------------------------------------------------------------------------

SAR_PROMPT = """\
You are a medicinal chemistry SAR analyst. Below is the full text of a \
J. Med. Chem. paper, followed by compound pairs that share the same \
scaffold but differ at 1-2 R-group positions, along with their measured \
activity values.

For EACH compound pair where the paper explicitly discusses the SAR, \
extract the authors' stated rationale.

Rules:
1. change_description: concise structural change including R-group position.
   Example: "isopropoxy -> cyclohexylmethoxy at R1"
2. effect: quantitative activity change with fold-change if calculable.
   Example: "Mnk1 IC50 230->45 nM (5.1x improvement)"
   Include ALL assay endpoints the authors discuss for this pair.
3. target_context:
   - "true"  if explained by target protein interaction (binding pocket
     shape, H-bond, hydrophobic contact, pi-stacking, water displacement)
   - "false" if explained by ADME, solubility, metabolic stability,
     selectivity vs off-targets, or other non-target properties
   - "mixed" if the paper discusses both
4. rationale: quote or closely paraphrase the authors' stated reason.
   If the paper discusses a group trend (e.g. "compounds with bulky R1
   groups showed decreased activity"), state that as the rationale for
   the specific pair. Write "not discussed" only if absolutely no
   relevant SAR analysis exists for this structural change.
5. evidence_page: page number where this SAR discussion appears.

IMPORTANT:
- Emit pairs where the paper discusses the SAR — either explicitly
  comparing the two compounds, or discussing a group of analogs that
  includes both (e.g. "compounds 6-10 showed improved selectivity").
- The paper refers to compounds by their labels (e.g. "2a", "compound 6").
  The pair listing shows both the internal ID (e.g. "t1-2a") and the
  paper label. Use the internal ID format (e.g. "t1-2a") for
  from_compound_id and to_compound_id in your output.
- Skip pairs with identical or missing activity data.
- If the paper discusses a trend across a series without naming specific
  pairs, pick the most illustrative pair from the listing that captures
  that SAR insight.

--- PAPER TEXT ---
{paper_text}

--- COMPOUND PAIRS ---
{pairs_text}
"""


# ---------------------------------------------------------------------------
# Paper text extraction — focus on results/discussion
# ---------------------------------------------------------------------------

_SKIP_SECTION = re.compile(
    r"(?i)"
    r"(?:"
    # These must appear as section headers — preceded by newline, possibly
    # with a section symbol (■), and followed by newline or end of text.
    # This avoids matching article metadata/navigation bars.
    r"(?:^|\n)\s*■?\s*(?:REFERENCES|BIBLIOGRAPHY)\s*(?:\n|$)"
    r"|(?:^|\n)\s*■?\s*(?:EXPERIMENTAL SECTION|EXPERIMENTAL PROCEDURES)\s*(?:\n|$)"
    r"|(?:^|\n)\s*■?\s*(?:CHEMISTRY|SYNTHETIC PROCEDURES)\s*(?:\n|$)"
    r"|(?:^|\n)\s*■?\s*(?:GENERAL (?:METHODS|PROCEDURES|INFORMATION))\s*(?:\n|$)"
    r"|(?:^|\n)\s*■?\s*(?:AUTHOR INFORMATION)\s*(?:\n|$)"
    r")",
)


def _extract_discussion_text(paper: Paper) -> str:
    """Extract results/discussion text, skipping experimental and references.

    Scans each page's text for section headers that signal experimental
    procedures or references, and drops everything from those pages onward.
    This focuses the prompt on the SAR-rich front half of the paper.
    """
    parts: list[str] = []
    for p in range(1, paper.n_pages + 1):
        text = paper.page_text(p)
        # Stop at references/experimental sections
        if _SKIP_SECTION.search(text):
            # Check if the section header is near the start of the page —
            # if so, skip this page entirely. If it's at the end, include
            # text up to the header.
            m = _SKIP_SECTION.search(text)
            if m.start() < len(text) * 0.3:
                break
            parts.append(text[: m.start()])
            break
        parts.append(text)

    result = "\n\n".join(parts)
    logger.debug(
        "discussion text: %d pages, %dk chars (of %d total pages)",
        len(parts), len(result) // 1000, paper.n_pages,
    )
    return result


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_sar_agent(
    paper: Paper,
    mol: MolAgentOutput,
    bio: BioAgentOutput,
    syn: SynAgentOutput,
) -> SARAgentOutput:
    """Extract structured SAR insights from compound pairs + paper text."""
    if not mol.compounds:
        logger.info("SARAgent: no compounds for %s, skipping", paper.filename)
        return SARAgentOutput()

    assay_map = _assay_lookup(bio.assays, mol.compounds)

    # Step 1: Generate compound pairs
    pairs = _build_pairs(mol.compounds, assay_map)
    if not pairs:
        logger.info("SARAgent: no valid pairs for %s, skipping", paper.filename)
        return SARAgentOutput()

    # Step 2: Get paper text — focus on results/discussion, skip
    # experimental procedures and references (these inflate the prompt
    # without adding SAR insight).
    paper_text = _extract_discussion_text(paper)

    # Step 3: Batch pairs into chunks that keep prompt under ~50k chars.
    # Large prompts (>80k) cause the model to return empty arrays.
    BATCH_SIZE = 20
    MAX_PAPER_TEXT = 40_000

    if len(paper_text) > MAX_PAPER_TEXT:
        paper_text = paper_text[:MAX_PAPER_TEXT]

    all_raw_notes: list[dict] = []
    for batch_start in range(0, len(pairs), BATCH_SIZE):
        batch = pairs[batch_start : batch_start + BATCH_SIZE]
        pairs_text_parts = []
        for i, (a, b, _nd) in enumerate(batch, batch_start + 1):
            pairs_text_parts.append(
                f"[Pair {i}]\n{_format_pair_context(a, b, assay_map)}"
            )
        pairs_text = "\n\n".join(pairs_text_parts)

        prompt = SAR_PROMPT.format(
            paper_text=paper_text, pairs_text=pairs_text,
        )

        logger.info(
            "SARAgent on %s: batch %d-%d of %d pairs, prompt ~%dk chars",
            paper.filename,
            batch_start + 1,
            batch_start + len(batch),
            len(pairs),
            len(prompt) // 1000,
        )

        result = call_text(prompt, schema=SAR_SUMMARY_SCHEMA)
        batch_notes = result.get("sar_notes", []) if isinstance(result, dict) else []
        all_raw_notes.extend(batch_notes)

    # Step 4: Parse into SARNoteRecords
    notes: list[SARNoteRecord] = []
    for rn in all_raw_notes:
        tc = rn.get("target_context", "mixed")
        if tc not in ("true", "false", "mixed"):
            tc = "mixed"
        notes.append(
            SARNoteRecord(
                from_compound_id=rn.get("from_compound_id"),
                to_compound_id=rn.get("to_compound_id"),
                change_description=rn.get("change_description", ""),
                effect=rn.get("effect"),
                target_context=tc,
                rationale=rn.get("rationale"),
                evidence_page=rn.get("evidence_page"),
            )
        )

    logger.info(
        "SARAgent: %d SAR notes (%d true, %d false, %d mixed)",
        len(notes),
        sum(1 for n in notes if n.target_context == "true"),
        sum(1 for n in notes if n.target_context == "false"),
        sum(1 for n in notes if n.target_context == "mixed"),
    )
    return SARAgentOutput(sar_notes=notes)
