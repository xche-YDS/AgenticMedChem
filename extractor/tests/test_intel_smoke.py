"""Smoke tests for the competitive-intelligence layer.

Unit tests run offline. The live crawl test is gated on
EXTRACTOR_RUN_INTEGRATION=1 (hits Google Patents).
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest


def test_imports():
    from extractor.intel import Hit, SourceBackend, FreeSourceBackend  # noqa
    from extractor.intel.watchlist import load_watchlist, Watchlist  # noqa
    from extractor.intel.monitor import run_monitor  # noqa
    from extractor.intel.digest import render_digest  # noqa
    assert isinstance(FreeSourceBackend(), SourceBackend)


def test_watchlist_parse_and_reject(tmp_path):
    from extractor.intel.watchlist import load_watchlist, WatchlistError

    wl = load_watchlist(
        Path(__file__).resolve().parent.parent / "intel" / "watchlist.yaml"
    )
    assert "Revolution Medicines" in wl.competitors
    assert "KRAS" in wl.targets
    assert wl.jurisdictions and "CN" in wl.jurisdictions
    assert wl.terms()[0][1] == "competitor"

    bad = tmp_path / "bad.yaml"
    bad.write_text("competitors: not-a-list\n")
    with pytest.raises(WatchlistError):
        load_watchlist(bad)

    empty = tmp_path / "empty.yaml"
    empty.write_text("jurisdictions: [US]\n")
    with pytest.raises(WatchlistError):
        load_watchlist(empty)


def test_chinese_section_anchors():
    from extractor.patents.sections import find_sections

    pages = [
        (2, "背景技术 蛋白降解领域"),
        (3, "发明内容 本发明提供一种化合物"),
        (4, "具体实施方式 各实施方案如下"),
        (10, "实施例 实施例1 化合物的制备"),
        (12, "生物活性测定 对化合物进行测试"),
        (14, "表 1 化合物 IC50 数据"),
        (20, "权利要求书 1. 一种式(I)化合物"),
    ]
    idx = find_sections(pages, n_pages=30)
    assert "CLAIMS" in idx.sections
    assert "EXAMPLES" in idx.sections
    assert "BIOLOGY" in idx.sections
    assert 14 in idx.table_pages.get(1, [])


def test_seen_set_diff(tmp_path):
    """is_discovered / insert_discovered behave as an idempotent seen-set."""
    from extractor.store import patents_store as store

    db = tmp_path / "patents.db"
    store.init_patents_db(db)
    with store.connect(db) as con:
        run_id = store.start_watch_run(con)
        assert not store.is_discovered(con, "CN119000001A")
        store.insert_discovered(
            con, "CN119000001A", watch_term="恒瑞医药",
            watch_kind="competitor", source="google", country="CN",
            title="一种molecular glue化合物", run_id=run_id,
        )
        assert store.is_discovered(con, "CN119000001A")
        # second insert is a no-op (UNIQUE), still one row
        store.insert_discovered(con, "CN119000001A", run_id=run_id)
        rows = store.fetch_discovered(con)
        assert len(rows) == 1
        assert rows[0]["country"] == "CN"
        pid = store.upsert_patent(
            con, "CN119000001A.pdf", publication_number="CN119000001A",
        )
        store.set_discovered_status(con, "CN119000001A", "extracted", paper_id=pid)
        assert store.fetch_discovered(con, status="extracted")[0][
            "publication_number"] == "CN119000001A"
        store.finish_watch_run(con, run_id, n_candidates=1, n_new=1, n_extracted=1)


def test_digest_render_from_fixture(tmp_path):
    from extractor.store import patents_store as store
    from extractor.intel.digest import render_digest

    db = tmp_path / "patents.db"
    store.init_patents_db(db)
    with store.connect(db) as con:
        run_id = store.start_watch_run(con)
        store.insert_discovered(
            con, "CN118000123A", watch_term="恒瑞医药",
            watch_kind="competitor", source="google", country="CN",
            title="KRAS G12D 抑制剂", priority_date="2025-03-01", run_id=run_id,
        )
        store.insert_discovered(
            con, "WO2025123456A1", watch_term="Revolution Medicines",
            watch_kind="competitor", source="google", country="WO",
            title="RAS(ON) tri-complex inhibitor",
            priority_date="2025-02-01", run_id=run_id,
        )
        store.finish_watch_run(con, run_id, n_candidates=2, n_new=2, n_extracted=0)

    out = tmp_path / "briefing.md"
    # exec summary will best-effort-skip if the Claude CLI is unavailable
    render_digest(db, run_id, out)
    md = out.read_text()
    assert "Patent Competitive Briefing" in md
    assert "New filings since last run" in md
    assert "Revolution Medicines" in md
    assert "⚑" in md  # the CN row is flagged
    assert "Landscape snapshot" in md
    assert "China" in md


@pytest.mark.skipif(
    os.environ.get("EXTRACTOR_RUN_INTEGRATION") != "1",
    reason="set EXTRACTOR_RUN_INTEGRATION=1 for the live Google crawl",
)
def test_monitor_dry_run_live(tmp_path):
    from extractor.intel.monitor import run_monitor
    from extractor.intel.watchlist import Watchlist

    wl = Watchlist(
        competitors=["Revolution Medicines"],
        targets=["GSPT1"],
        chemotypes=["molecular glue"],
        jurisdictions=["WO"],
        lookback_days=365,
        max_extract_per_run=0,
    )
    db = tmp_path / "patents.db"
    res = run_monitor(
        wl, db_path=db, work_dir=tmp_path / "work", dry_run=True, max_pages=1,
    )
    assert res.candidates >= 0
    assert res.extracted == 0  # dry-run never extracts
    # re-run is idempotent: every candidate already in seen-set → 0 new
    res2 = run_monitor(
        wl, db_path=db, work_dir=tmp_path / "work", dry_run=True, max_pages=1,
    )
    assert res2.new == 0
