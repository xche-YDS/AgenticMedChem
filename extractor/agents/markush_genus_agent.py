"""MarkushGenusAgent — capture the generic (Markush) formula from claim 1.

Patents publish a generic scaffold + R-group value lists ("R¹ = H, alkyl
of C1–C6, halo, OH, NH₂") in addition to per-example exemplifications.
This agent reads the claim-1 page(s) and returns:

    {
      "scaffold_smiles": "[*:1]c1ccc2[nH]ccc2c1[*:2]",
      "r_groups": [
        {"label":"R1","definition_text":"H, alkyl(C1–C6), halo, OH, NH2","raw_text":"..."},
        ...
      ],
      "source_page": 12
    }

Stored verbatim in the `markush_definitions` table. We do NOT enumerate
the R-group combinations — leaf compounds with bio data already come from
the example tables via MolAgent.
"""
from __future__ import annotations

import logging
from pathlib import Path

from ..llm import call_vision, LLMError, LLMTimeoutError
from ..patents.loader import PatentPaper
from .base import MarkushGenusOutput, MarkushGenusRecord

logger = logging.getLogger(__name__)


GENUS_SCHEMA = {
    "type": "object",
    "properties": {
        "has_markush": {
            "type": "boolean",
            "description": "True iff the page(s) define a generic chemical formula "
                           "(scaffold + variable R-group definitions).",
        },
        "claim_number": {
            "type": "string",
            "description": "Claim number where the formula is defined, e.g. '1' or '1a'. "
                           "Empty if the formula appears outside the claims.",
        },
        "scaffold_smiles": {
            "type": "string",
            "description": "SMILES of the Markush scaffold with attachment points as "
                           "[*:1], [*:2], etc. — one numbered dummy atom per R-group. "
                           "If the scaffold itself contains variable ring atoms "
                           "(e.g. 'X is N or CH'), encode the most-cited variant and "
                           "note the variants in the R-group list.",
        },
        "r_groups": {
            "type": "array",
            "description": "One entry per Markush variable defined on the scaffold.",
            "items": {
                "type": "object",
                "properties": {
                    "label": {
                        "type": "string",
                        "description": "Variable name as printed: 'R1','R2','Ra','X','Y',...",
                    },
                    "definition_text": {
                        "type": "string",
                        "description": "Concise normalized list of allowed values, "
                                       "e.g. 'H, alkyl(C1-C6), halo, OH, NH2, "
                                       "phenyl optionally substituted with halo or OH'.",
                    },
                    "raw_text": {
                        "type": "string",
                        "description": "Verbatim paragraph defining this variable.",
                    },
                },
                "required": ["label", "definition_text"],
            },
        },
    },
    "required": ["has_markush", "r_groups"],
}


GENUS_PROMPT = """You are reading the claims section of a chemistry patent.

Your job: extract the **generic Markush formula** — a scaffold drawn with
variable groups R1, R2, X, Y, etc., followed by paragraphs defining what
each variable can be.

Return:

1. `scaffold_smiles`: SMILES with **[*:1], [*:2], ...** at each variable
   attachment point. One numbered dummy atom per R-group. Preserve aromatic
   atoms with lowercase letters (c, n, o, s).

2. `r_groups`: one entry per variable. For each:
   - `label`: the variable name as printed (e.g. 'R1','Ra','X').
   - `definition_text`: a NORMALIZED, COMPACT list of allowed values.
     Example: 'H, alkyl(C1-C6), halo, OH, NH2, phenyl optionally
     substituted with 1-3 halo'.
   - `raw_text`: the verbatim paragraph from the claim defining this
     variable. Copy as-is, including the variable name prefix.

3. `claim_number`: the claim where this formula is defined (usually '1').

If the page(s) do not contain a Markush formula, set `has_markush: false`
and return an empty `r_groups` list.

Rules:
- Do NOT enumerate combinations. We want the genus definition, not the
  product set.
- If the scaffold drawing has an explicit ring atom variable like 'X is N
  or CH', encode the **most common** form in `scaffold_smiles` (e.g. use 'n'
  if N is option 1) and capture the alternatives in `r_groups`.
- Use [*:N] dummy attachment points, NOT 'R1' inside the SMILES.
- Skip purely textual claims (process/method claims) with no drawn formula.
"""


def run_markush_genus_agent(
    pp: PatentPaper,
    *,
    max_pages: int = 4,
) -> MarkushGenusOutput:
    """Run the genus-capture agent on the first few CLAIMS pages.

    `max_pages` caps how many pages we send to vision; claim 1 + a couple
    of definition pages is usually plenty. We send page images sequentially
    (not as one giant call) so a busy CLAIMS page doesn't blow the timeout.
    """
    output = MarkushGenusOutput()
    # Patent genus formulas are typically drawn as Formula (I) inside the
    # DESCRIPTION or SUMMARY section, with the claim text just referencing
    # the formula by name. Search there first; CLAIMS is a last resort
    # because claim pages are usually text-only.
    primary = pp.sections.pages_for("SUMMARY", "DESCRIPTION")
    # Fallback: a few pages immediately preceding the first SAR table —
    # patents with no detected SUMMARY/DESCRIPTION anchor (common when
    # OCR garbles the header) still draw Formula (I) right before the
    # example list.
    table_pages = pp.sections.table_page_list()
    near_table_fallback: list[int] = []
    if table_pages:
        first_t = table_pages[0]
        near_table_fallback = [
            p for p in range(max(1, first_t - 4), first_t) if p >= 1
        ]
    pages = primary or near_table_fallback or pp.sections.pages_for("CLAIMS")
    if not pages:
        logger.info("MarkushGenusAgent: no anchor section, skipping")
        return output

    head = pages[:max_pages]
    logger.info(
        "MarkushGenusAgent: scanning %d page(s): %s",
        len(head), head,
    )
    pages = head

    for page_num in pages:
        try:
            img = pp.page_image(page_num, dpi=400)
            # 600s budget — the default Claude CLI timeout. 240s often
            # exhausted when MolAgent saturates the CLI semaphore in parallel.
            result = call_vision(
                GENUS_PROMPT, image_paths=[img], schema=GENUS_SCHEMA,
                timeout=600,
            )
        except LLMTimeoutError:
            logger.warning("MarkushGenusAgent: timeout on page %d", page_num)
            continue
        except LLMError as e:
            logger.warning("MarkushGenusAgent: LLM error on page %d: %s", page_num, e)
            continue

        if not isinstance(result, dict) or not result.get("has_markush"):
            continue
        r_groups = result.get("r_groups") or []
        scaffold = result.get("scaffold_smiles") or None
        # We require at least scaffold OR r_groups to be useful
        if not scaffold and not r_groups:
            continue
        output.definitions.append(MarkushGenusRecord(
            claim_number=result.get("claim_number") or None,
            scaffold_smiles=scaffold,
            r_groups=r_groups,
            source_page=page_num,
        ))
        logger.info(
            "MarkushGenusAgent: captured genus on page %d (scaffold=%s, %d R-groups)",
            page_num, bool(scaffold), len(r_groups),
        )
        # Stop after the first successful capture — claim 1 is the canonical
        # genus; later mentions are narrowing dependent claims.
        if scaffold and r_groups:
            break

    logger.info("MarkushGenusAgent: %d genus definition(s)", len(output.definitions))
    return output
