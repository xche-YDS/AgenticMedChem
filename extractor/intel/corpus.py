"""Resumable patent-corpus builder.

Unit of work = one `(seed, kind, jurisdiction, date-window)` cursor cell.
`bootstrap` enumerates yearly windows since_year→now per seed per
jurisdiction; each cell is crawled once and marked `done` — re-runs skip
`done` cells, so the build never re-scans from the beginning. `refresh`
appends only a `[watermark, today)` cell per seed. Extraction reuses
`extract_patent` + the LLM/OCR caches, so an interrupted build resumes
cheaply.
"""
from __future__ import annotations

import datetime as _dt
import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..patents.fetcher import (
    fetch_family_members,
    fetch_biblio_summary_auto,
    heuristic_family_key,
    parse_number,
    search_publications,
)
from ..store import patents_store as store
from .watchlist import Watchlist

logger = logging.getLogger(__name__)

_PAGE_SIZE = 100   # Google XHR page cap; a full page ⇒ likely truncation


@dataclass
class CorpusResult:
    run_id: int
    mode: str                       # 'bootstrap' | 'refresh'
    cells_total: int = 0
    cells_done: int = 0
    cells_failed: int = 0
    cells_split: int = 0
    discovered_new: int = 0
    family_members: int = 0
    extracted: int = 0
    failed_extract: int = 0
    dry_run: bool = False


def _year_windows(since_year: int) -> list[tuple[str, str]]:
    """[ (YYYY-01-01, (YYYY+1)-01-01) ] for since_year .. current year."""
    now = _dt.date.today().year
    return [
        (f"{y}-01-01", f"{y + 1}-01-01")
        for y in range(since_year, now + 1)
    ]


def _quarter_windows(year: int) -> list[tuple[str, str]]:
    qs = ["01-01", "04-01", "07-01", "10-01", "01-01"]
    out = []
    for i in range(4):
        a = f"{year}-{qs[i]}"
        b = (f"{year}-{qs[i + 1]}" if i < 3 else f"{year + 1}-01-01")
        out.append((a, b))
    return out


def build_cursor_cells(
    con, watchlist: Watchlist, since_year: int
) -> int:
    """Idempotently enumerate yearly cells for every
    (seed,kind) × jurisdiction. Existing cells keep their status.
    Returns the number of cells now present for this watchlist.
    """
    n = 0
    for term, kind in watchlist.terms():
        for juris in watchlist.jurisdictions:
            for ws, we in _year_windows(since_year):
                store.upsert_cursor_cell(
                    con, seed=term, seed_kind=kind, jurisdiction=juris,
                    window_start=ws, window_end=we,
                )
                n += 1
    return n


def _crawl_cell(cell: dict, chemotype_query: str) -> list[dict]:
    """One date-windowed Google search for a cursor cell."""
    kind = cell["seed_kind"]
    term = cell["seed"]
    juris = cell["jurisdiction"]
    if kind == "competitor":
        return search_publications(
            chemotype_query or "", assignee=term,
            country=juris, after=cell["window_start"],
            before=cell["window_end"], max_pages=3,
        )
    return search_publications(
        term, country=juris, after=cell["window_start"],
        before=cell["window_end"], max_pages=3,
    )


def _record_hit(con, h: dict, run_id: int, kind: str, term: str) -> bool:
    """Insert one hit into the discovered seen-set. Returns True if new."""
    pn = h.get("publication_number")
    if not pn or store.is_discovered(con, pn):
        return False
    try:
        cc = parse_number(pn).country
    except ValueError:
        cc = ""
    store.insert_discovered(
        con, pn, watch_term=term, watch_kind=kind, source="google",
        country=cc, title=h.get("title"), priority_date=h.get("priority_date"),
        run_id=run_id,
    )
    return True


def _resolve_family(con, pn: str) -> int:
    """Scrape the family for a newly-discovered pub, record links, and
    enqueue any sibling not yet in `discovered`. Returns members added.
    """
    try:
        members = fetch_family_members(pn)
    except Exception as e:
        logger.warning("family scrape failed %s: %s", pn, e)
        members = []

    if members:
        fam_key = pn  # representative = the pub we scraped from
        store.insert_family_member(
            con, family_key=fam_key, publication_number=pn,
            country=(parse_number(pn).country if _safe(pn) else None),
            relation="self", discovered_via=pn,
        )
    else:
        # Heuristic fallback so siblings still group when scrape is empty
        try:
            bib = fetch_biblio_summary_auto(pn)
        except Exception:
            bib = {}
        fam_key = heuristic_family_key(bib)
        store.insert_family_member(
            con, family_key=fam_key, publication_number=pn,
            country=(parse_number(pn).country if _safe(pn) else None),
            relation="self", discovered_via=pn,
        )
        return 0

    added = 0
    for m in members:
        mpn = m["publication_number"]
        store.insert_family_member(
            con, family_key=fam_key, publication_number=mpn,
            country=m.get("country"), relation="also_published_as",
            discovered_via=pn,
        )
        # Enqueue sibling for extraction (user chose: extract every member)
        if not store.is_discovered(con, mpn):
            store.insert_discovered(
                con, mpn, watch_term=f"family:{pn}", watch_kind="family",
                source="google", country=m.get("country"),
            )
            added += 1
    return added


def _safe(pn: str) -> bool:
    try:
        parse_number(pn)
        return True
    except ValueError:
        return False


def _drain_extraction(db_path: Path, work_dir: Path, budget: int) -> tuple[int, int]:
    """Extract up to `budget` pending discovered pubs. Returns
    (n_extracted, n_failed). CN OCR is auto-selected inside the pipeline.
    """
    from ..patents.pipeline import extract_patent

    with store.connect(db_path) as con:
        pending = store.fetch_discovered(con, status="pending")
    ext = fail = 0
    for row in pending:
        if ext + fail >= budget:
            break
        pn = row["publication_number"]
        try:
            res = extract_patent(
                publication_number=pn, db_path=db_path,
                work_dir=work_dir, result_dir=work_dir / "results",
                fetch_biblio_meta=True,
            )
            with store.connect(db_path) as con:
                store.set_discovered_status(
                    con, pn, "extracted", paper_id=res.paper_id
                )
            ext += 1
            logger.info("extracted %s (paper_id=%s)", pn, res.paper_id)
        except Exception as e:
            logger.exception("extract failed %s", pn)
            with store.connect(db_path) as con:
                store.set_discovered_status(
                    con, pn, "failed", notes=str(e)[:300]
                )
            fail += 1
    return ext, fail


def _run(
    watchlist: Watchlist,
    *,
    db_path: Path,
    work_dir: Path,
    mode: str,
    budget: int,
    dry_run: bool,
) -> CorpusResult:
    store.init_patents_db(db_path)
    cq = watchlist.chemotype_query
    with store.connect(db_path) as con:
        run_id = store.start_watch_run(con, dry_run=dry_run)

    res = CorpusResult(run_id=run_id, mode=mode, dry_run=dry_run)

    # ---- enumerate the cells for this mode ----
    with store.connect(db_path) as con:
        if mode == "bootstrap":
            build_cursor_cells(con, watchlist, watchlist.since_year)
        else:  # refresh: one [watermark|since, today) cell per seed×juris
            today = _dt.date.today().isoformat()
            for term, kind in watchlist.terms():
                for juris in watchlist.jurisdictions:
                    wm = store.cursor_watermark(
                        con, seed=term, seed_kind=kind, jurisdiction=juris
                    ) or f"{watchlist.since_year}-01-01"
                    if wm < today:
                        store.upsert_cursor_cell(
                            con, seed=term, seed_kind=kind,
                            jurisdiction=juris, window_start=wm,
                            window_end=today,
                        )
        cells = store.pending_cursor_cells(con)
    res.cells_total = len(cells)
    logger.info("%s: %d pending cells", mode, len(cells))

    # ---- crawl each pending cell ----
    for cell in cells:
        try:
            hits = _crawl_cell(cell, cq)
        except Exception as e:
            logger.warning("cell crawl failed (%s): %s", cell["id"], e)
            with store.connect(db_path) as con:
                store.mark_cursor(con, cell["id"], "failed", run_id=run_id)
            res.cells_failed += 1
            continue

        # Result-cap → split a yearly cell into quarters and retry later
        yr = cell["window_start"][:4]
        is_year = (cell["window_start"].endswith("-01-01")
                   and cell["window_end"] == f"{int(yr) + 1}-01-01")
        if len(hits) >= _PAGE_SIZE and is_year:
            with store.connect(db_path) as con:
                for qa, qb in _quarter_windows(int(yr)):
                    store.upsert_cursor_cell(
                        con, seed=cell["seed"], seed_kind=cell["seed_kind"],
                        jurisdiction=cell["jurisdiction"],
                        window_start=qa, window_end=qb,
                    )
                store.mark_cursor(con, cell["id"], "done",
                                  n_found=len(hits), run_id=run_id)
            res.cells_split += 1
            res.cells_done += 1
            # fall through: still record this page's hits (dup-safe)

        with store.connect(db_path) as con:
            for h in hits:
                if _record_hit(con, h, run_id, cell["seed_kind"], cell["seed"]):
                    res.discovered_new += 1
                    if not dry_run:
                        res.family_members += _resolve_family(
                            con, h["publication_number"]
                        )
            if not (len(hits) >= _PAGE_SIZE and is_year):
                store.mark_cursor(con, cell["id"], "done",
                                  n_found=len(hits), run_id=run_id)
                res.cells_done += 1

    # ---- extract (skipped on dry-run) ----
    if not dry_run and budget > 0:
        res.extracted, res.failed_extract = _drain_extraction(
            db_path, work_dir, budget
        )

    with store.connect(db_path) as con:
        store.finish_watch_run(
            con, run_id,
            n_candidates=res.cells_total,
            n_new=res.discovered_new,
            n_extracted=res.extracted,
            notes=f"{mode}{' dry-run' if dry_run else ''}",
        )
    return res


def bootstrap(
    watchlist: Watchlist, *, db_path: Path, work_dir: Path,
    budget: int = 25, dry_run: bool = False,
) -> CorpusResult:
    return _run(watchlist, db_path=db_path, work_dir=work_dir,
                mode="bootstrap", budget=budget, dry_run=dry_run)


def refresh(
    watchlist: Watchlist, *, db_path: Path, work_dir: Path,
    budget: int = 25, dry_run: bool = False,
) -> CorpusResult:
    return _run(watchlist, db_path=db_path, work_dir=work_dir,
                mode="refresh", budget=budget, dry_run=dry_run)
