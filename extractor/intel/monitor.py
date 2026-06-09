"""Scheduled competitor-watch engine.

    crawl watchlist → diff vs `discovered` seen-set → record new →
    extract up to a cap → write a `watch_runs` row

Idempotent: the `discovered` table is the seen-set, so a re-run never
re-extracts a publication it has already processed. A rate-limit-clipped
run resumes cheaply next time because (a) only unseen pubs are touched and
(b) the extractor's LLM/OCR caches replay prior work for free.
"""
from __future__ import annotations

import datetime as _dt
import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..store import patents_store as store
from . import FreeSourceBackend, Hit, SourceBackend
from .watchlist import Watchlist

logger = logging.getLogger(__name__)


@dataclass
class MonitorResult:
    run_id: int
    candidates: int = 0
    new: int = 0
    extracted: int = 0
    failed: int = 0
    dry_run: bool = False
    new_hits: list[Hit] = field(default_factory=list)
    digest_path: str | None = None


def _after_date(lookback_days: int) -> str:
    d = _dt.date.today() - _dt.timedelta(days=lookback_days)
    return d.strftime("%Y%m%d")


def run_monitor(
    watchlist: Watchlist,
    *,
    db_path: Path,
    work_dir: Path,
    backend: SourceBackend | None = None,
    dry_run: bool = False,
    max_extract: int | None = None,
    max_pages: int = 3,
) -> MonitorResult:
    """Crawl the watchlist and extract genuinely-new filings.

    `dry_run=True` does crawl + seen-set diff + record only (no PDF
    download, no extraction) — safe to run anytime and costs no quota.
    """
    backend = backend or FreeSourceBackend()
    store.init_patents_db(db_path)
    cap = (
        watchlist.max_extract_per_run
        if max_extract is None else max_extract
    )
    after = _after_date(watchlist.lookback_days)

    with store.connect(db_path) as con:
        run_id = store.start_watch_run(con, dry_run=dry_run)

    # ---- 1. Crawl every (term, kind) × jurisdiction ----
    all_hits: dict[str, Hit] = {}      # publication_number -> Hit (first wins)
    for term, kind in watchlist.terms():
        q = watchlist.chemotype_query if kind == "competitor" else ""
        for juris in watchlist.jurisdictions:
            try:
                hits = backend.search(
                    term, kind, query=q, country=juris,
                    after=after, max_pages=max_pages,
                )
            except Exception as e:
                logger.warning("search failed term=%r juris=%s: %s",
                               term, juris, e)
                continue
            for h in hits:
                all_hits.setdefault(h.publication_number, h)
        logger.info("crawled %s %r → running unique total %d",
                    kind, term, len(all_hits))

    candidates = len(all_hits)

    # ---- 2. Diff vs seen-set, 3. record new ----
    new_hits: list[Hit] = []
    with store.connect(db_path) as con:
        for pn, h in all_hits.items():
            if store.is_discovered(con, pn):
                continue
            store.insert_discovered(
                con, pn,
                watch_term=h.watch_term,
                watch_kind=h.watch_kind,
                source=h.source,
                country=h.country,
                title=h.title,
                priority_date=h.priority_date,
                run_id=run_id,
            )
            new_hits.append(h)

    logger.info("monitor: %d candidates, %d new (cap=%d, dry_run=%s)",
                candidates, len(new_hits), cap, dry_run)

    result = MonitorResult(
        run_id=run_id, candidates=candidates, new=len(new_hits),
        dry_run=dry_run, new_hits=new_hits,
    )

    # ---- 4. Extract up to the cap ----
    if not dry_run:
        from ..patents.pipeline import extract_patent

        to_extract = new_hits[:cap]
        for h in to_extract:
            try:
                res = extract_patent(
                    publication_number=h.publication_number,
                    db_path=db_path,
                    work_dir=work_dir,
                    result_dir=work_dir / "results",
                    fetch_biblio_meta=True,
                )
                with store.connect(db_path) as con:
                    store.set_discovered_status(
                        con, h.publication_number, "extracted",
                        paper_id=res.paper_id,
                    )
                result.extracted += 1
                logger.info("extracted %s (paper_id=%s)",
                            h.publication_number, res.paper_id)
            except Exception as e:
                logger.exception("extract failed %s", h.publication_number)
                with store.connect(db_path) as con:
                    store.set_discovered_status(
                        con, h.publication_number, "failed",
                        notes=str(e)[:300],
                    )
                result.failed += 1
        # Anything past the cap stays 'pending' → picked up next run.
        if len(new_hits) > cap:
            logger.info("%d new pubs deferred past cap → next run",
                        len(new_hits) - cap)

    # ---- 5. Close the run row ----
    with store.connect(db_path) as con:
        store.finish_watch_run(
            con, run_id,
            n_candidates=candidates,
            n_new=len(new_hits),
            n_extracted=result.extracted,
            notes="dry-run" if dry_run else None,
        )
    return result
