"""MemPalace adapter — stub for KnowledgeIntegrationAgent output.

MemPalace holds distilled cross-paper SAR insights (the 'wisdom layer').
Per-paper structured rows stay in SQLite; this adapter is only used by
the KnowledgeIntegrationAgent after all 29 papers are extracted.

Not wired up yet — we fill this in once SQLite extraction is solid.
See: https://github.com/milla-jovovich/mempalace/tree/main
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Insight:
    """A cross-paper SAR insight ready for MemPalace storage."""
    topic: str                  # 'metabolic stability', 'PIM selectivity', etc.
    claim: str                  # the insight itself
    evidence_paper_ids: list[int]
    confidence: str             # 'low','medium','high'
    tags: list[str]


class MemPalaceStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._kg = None
        self._searcher = None

    def connect(self) -> None:
        """Lazy import so MemPalace isn't required for SQLite-only runs."""
        try:
            from mempalace import KnowledgeGraph, Searcher  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "mempalace not installed. `pip install mempalace`"
            ) from e
        self.root.mkdir(parents=True, exist_ok=True)
        self._kg = KnowledgeGraph(str(self.root))
        self._searcher = Searcher(self._kg)
        logger.info("mempalace connected at %s", self.root)

    def write_insight(self, insight: Insight) -> None:
        raise NotImplementedError("hook up after KIntegrationAgent is done")

    def search(self, query: str, k: int = 5):
        raise NotImplementedError("hook up after KIntegrationAgent is done")
