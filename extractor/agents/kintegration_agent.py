"""KnowledgeIntegrationAgent — cross-paper synthesis → MemPalace.

Runs ONCE after all 29 papers are extracted and reviewed. Reads the
SQLite DB, finds common patterns / contradictions / cumulative
evidence across papers, and writes distilled insights to MemPalace.

This is the wisdom layer: "bulky lipophilic R2 groups improve Mnk
selectivity over PIM", "morpholine at R1 is a common solubility fix",
etc. — claims that span multiple papers.

Not part of per-paper pipeline. Invoked via `run.py integrate`.

Current state: stub.
"""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def run_kintegration_agent(db_path: Path, mempalace_root: Path) -> int:
    """Return number of insights written. TODO: implement."""
    logger.info("KIntegrationAgent stub (db=%s)", db_path)
    return 0
