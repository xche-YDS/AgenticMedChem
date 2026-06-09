"""Competitive-intelligence layer.

Sits on top of the passive patent extractor (`extractor/patents/`). The
`monitor` engine crawls free public sources for a user-defined watchlist,
auto-extracts genuinely-new filings (including Chinese-language ones), and
`digest` renders a Markdown/HTML competitive briefing.

`SourceBackend` is the seam a future commercial provider (PharmaCube,
Patsnap/Zhihuiya) can implement without touching monitor.py — it depends
only on this Protocol. The shipped `FreeSourceBackend` wraps the existing
Google-Patents-XHR + OPS fetchers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass
class Hit:
    """One search result, source-agnostic."""
    publication_number: str
    title: str = ""
    assignee: str = ""
    priority_date: str | None = None
    publication_date: str | None = None
    country: str = ""
    source: str = "google"            # google|ops|<commercial>
    watch_term: str = ""              # the watchlist entry that matched
    watch_kind: str = ""              # competitor|target|chemotype
    pdf_hint: str | None = None       # backend-specific PDF locator, optional


@runtime_checkable
class SourceBackend(Protocol):
    """Pluggable patent source. Implement this to add a commercial provider."""

    name: str

    def search(
        self,
        term: str,
        kind: str,
        *,
        query: str = "",
        country: str | None = None,
        after: str | None = None,
        max_pages: int = 3,
    ) -> list[Hit]:
        """Return hits for one watch term within one jurisdiction (or all
        if `country` is None). `kind` is competitor|target|chemotype.
        """
        ...

    def fetch_pdf(self, publication_number: str) -> Path:
        """Download the PDF, return a local path."""
        ...


class FreeSourceBackend:
    """Google Patents XHR (covers CN) + EPO OPS PDF fallback.

    Reuses extractor.patents.fetcher wholesale — no new network code.
    """

    name = "free"

    def search(
        self,
        term: str,
        kind: str,
        *,
        query: str = "",
        country: str | None = None,
        after: str | None = None,
        max_pages: int = 3,
    ) -> list[Hit]:
        from ..patents.fetcher import (
            parse_number,
            search_assignee_publications,
            search_publications,
        )

        if kind == "competitor":
            raw = search_assignee_publications(
                term, query=query, max_pages=max_pages,
            )
        else:  # target | chemotype → free-text search
            raw = search_publications(
                term, country=country, after=after, max_pages=max_pages,
            )

        hits: list[Hit] = []
        for r in raw:
            pn = r.get("publication_number")
            if not pn:
                continue
            try:
                cc = parse_number(pn).country
            except ValueError:
                cc = ""
            # Honour the jurisdiction filter for assignee searches too
            # (the assignee XHR endpoint ignores country=).
            if country and cc and cc != country:
                continue
            hits.append(Hit(
                publication_number=pn,
                title=r.get("title", "") or "",
                assignee=r.get("assignee", "") or "",
                priority_date=r.get("priority_date"),
                publication_date=r.get("publication_date"),
                country=cc,
                source="google",
                watch_term=term,
                watch_kind=kind,
                pdf_hint=r.get("pdf"),
            ))
        return hits

    def fetch_pdf(self, publication_number: str) -> Path:
        from ..patents.fetcher import fetch_patent_pdf
        return fetch_patent_pdf(publication_number)
