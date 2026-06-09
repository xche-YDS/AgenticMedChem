"""Smoke tests for the resumable corpus builder.

Unit tests run offline. The live crawl test is gated on
EXTRACTOR_RUN_INTEGRATION=1.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest


def test_imports():
    from extractor.intel.corpus import (  # noqa: F401
        bootstrap, refresh, build_cursor_cells,
        _year_windows, _quarter_windows,
    )
    from extractor.patents.fetcher import (  # noqa: F401
        fetch_family_members, heuristic_family_key,
    )


def test_year_and_quarter_windows():
    from extractor.intel.corpus import _year_windows, _quarter_windows
    yw = _year_windows(2023)
    assert yw[0] == ("2023-01-01", "2024-01-01")
    assert all(a < b for a, b in yw)
    qw = _quarter_windows(2024)
    assert qw == [
        ("2024-01-01", "2024-04-01"), ("2024-04-01", "2024-07-01"),
        ("2024-07-01", "2024-10-01"), ("2024-10-01", "2025-01-01"),
    ]


def test_build_cursor_cells_idempotent_and_resume(tmp_path):
    from extractor.intel.corpus import build_cursor_cells
    from extractor.intel.watchlist import Watchlist
    from extractor.store import patents_store as store

    db = tmp_path / "patents.db"
    store.init_patents_db(db)
    wl = Watchlist(
        competitors=["Monte Rosa"], targets=["GSPT1"],
        jurisdictions=["US", "WO"], since_year=2023,
    )
    with store.connect(db) as con:
        n1 = build_cursor_cells(con, wl, 2023)
        n2 = build_cursor_cells(con, wl, 2023)  # idempotent
        # 2 seeds × 2 juris × 4 years (2023..2026) = 16
        assert n1 == n2 == 16
        pend = store.pending_cursor_cells(con)
        assert len(pend) == 16

        # mark half done → resume returns only the rest
        for c in pend[:8]:
            store.mark_cursor(con, c["id"], "done", n_found=3)
        pend2 = store.pending_cursor_cells(con)
        assert len(pend2) == 8
        assert all(c["status"] != "done" for c in pend2)


def test_cursor_watermark(tmp_path):
    from extractor.intel.corpus import build_cursor_cells
    from extractor.intel.watchlist import Watchlist
    from extractor.store import patents_store as store

    db = tmp_path / "patents.db"
    store.init_patents_db(db)
    wl = Watchlist(competitors=["Acme"], jurisdictions=["US"],
                   since_year=2023)
    with store.connect(db) as con:
        build_cursor_cells(con, wl, 2023)
        cells = sorted(store.pending_cursor_cells(con),
                       key=lambda c: c["window_start"])
        # mark 2023, 2024, 2025 done; leave 2026 pending
        for c in cells[:3]:
            store.mark_cursor(con, c["id"], "done")
        wm = store.cursor_watermark(
            con, seed="Acme", seed_kind="competitor", jurisdiction="US"
        )
        assert wm == "2026-01-01"  # window_end of the 2025 cell


def test_family_region_scrape_excludes_citations():
    from extractor.patents.fetcher import _FAMILY_START_RE, _FAMILY_END_RE, _PN_TOKEN_RE
    html = (
        "<h1>WO2025078667A1</h1>"
        "<section><h2>Also Published As</h2>"
        '<a href="/patent/US20250171420A1/en">US20250171420A1</a>'
        '<a href="/patent/EP4500001A1/en">EP4500001A1</a>'
        '<a href="/patent/CN119000123A/en">CN119000123A</a>'
        "</section>"
        '<section><h2>Patent Citations</h2>'
        '<a href="/patent/US7777777B2/en">US7777777B2</a></section>'
    )
    m0 = _FAMILY_START_RE.search(html)
    assert m0
    region = html[m0.start():]
    m1 = _FAMILY_END_RE.search(region, 1)
    if m1:
        region = region[: m1.start()]
    toks = set(_PN_TOKEN_RE.findall(region))
    assert {"US20250171420A1", "EP4500001A1", "CN119000123A"} <= toks
    assert "US7777777B2" not in toks  # citation must not leak


def test_heuristic_family_key():
    from extractor.patents.fetcher import heuristic_family_key
    k = heuristic_family_key(
        {"assignee": "Monte Rosa Therapeutics, Inc.",
         "priority_date": "2023-10-13"}
    )
    assert k.startswith("H:2023-10-13:monterosa")


@pytest.mark.skipif(
    os.environ.get("EXTRACTOR_RUN_INTEGRATION") != "1",
    reason="set EXTRACTOR_RUN_INTEGRATION=1 for the live dry-run/resume test",
)
def test_bootstrap_dry_run_resume_live(tmp_path):
    """Dry-run bootstrap on a tiny watchlist, then re-run → done cells
    are skipped and discovered has no dups (the resume guarantee).
    """
    from extractor.intel.corpus import bootstrap
    from extractor.intel.watchlist import Watchlist
    from extractor.store import patents_store as store

    wl = Watchlist(
        competitors=["Revolution Medicines"],
        jurisdictions=["WO"], since_year=2024, max_extract_per_run=0,
    )
    db = tmp_path / "patents.db"
    work = tmp_path / "work"
    r1 = bootstrap(wl, db_path=db, work_dir=work, budget=0, dry_run=True)
    assert r1.cells_total >= 1
    assert r1.extracted == 0
    with store.connect(db) as con:
        d1 = len(store.fetch_discovered(con))
        done1 = sum(1 for c in store.cursor_summary(con)
                    for _ in [c] if c["done"])
    # re-run: all cells already done → nothing pending, no dup discovered
    r2 = bootstrap(wl, db_path=db, work_dir=work, budget=0, dry_run=True)
    assert r2.cells_total == 0  # no pending cells remain
    with store.connect(db) as con:
        d2 = len(store.fetch_discovered(con))
    assert d2 == d1  # idempotent: no duplicate discoveries
