"""ReviewerAgent — verify extracted records against the PDF.

For each paper, re-reads the paper and checks the SQLite rows produced
by Mol/Bio/Syn/SAR. Flags mismatches, missing data, or suspected
hallucinations into review_flags.

Typical checks:
  - Every compound from a table has an IC50/EC50 (if the table claims to)
  - Scaffold SMILES parses in RDKit
  - Every SAR note's target_context label matches what the paper says
  - No compound labels from the paper are missing from compounds
  - Reaction yields look sane (0-100%)

Current state: stub.
"""
from __future__ import annotations

import logging

from ..loader import Paper
from .base import BioAgentOutput, MolAgentOutput, ReviewerOutput, SARAgentOutput, SynAgentOutput

logger = logging.getLogger(__name__)


REVIEWER_SCHEMA = {
    "type": "object",
    "properties": {
        "flags": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "table_name": {"type": "string", "enum": [
                        "compounds", "scaffolds", "assays", "reactions",
                        "sar_notes", "review_flags",
                    ]},
                    "row_id": {"type": ["integer", "null"]},
                    "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                    "flag_type": {"type": "string", "enum": [
                        "missing", "mismatch", "hallucination", "parse_error", "other",
                    ]},
                    "description": {"type": "string"},
                    "suggested_fix": {"type": "string"},
                },
                "required": ["table_name", "severity", "flag_type", "description"],
            },
        },
    },
    "required": ["flags"],
}


def run_reviewer_agent(
    paper: Paper,
    mol: MolAgentOutput,
    bio: BioAgentOutput,
    syn: SynAgentOutput,
    sar: SARAgentOutput,
) -> ReviewerOutput:
    """TODO: implement verification pass."""
    logger.info("ReviewerAgent stub called on %s", paper.filename)
    return ReviewerOutput()
