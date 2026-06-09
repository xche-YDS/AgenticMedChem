#!/usr/bin/env python3
"""Patent competitive-intelligence CLI.

    python -m extractor.intel.run monitor   [--watchlist PATH] [--dry-run]
                                            [--max-extract N] [--no-digest]
    python -m extractor.intel.run digest    [--run latest|<id>] [--out PATH] [--html]
    python -m extractor.intel.run watchlist [--validate] [--watchlist PATH]
    python -m extractor.intel.run seen      [--status pending|extracted|failed]

Scheduling is external — the command is idempotent (the `discovered`
seen-set guarantees no pub is re-extracted), so a weekly cron/launchd
trigger is safe. Sample launchd plist:
extractor/intel/com.medchem.patentwatch.plist
(cron equivalent:
  0 7 * * 1  cd /path/to/medchem && \
    /Users/Yvonne/opt/anaconda3/bin/python -m extractor.intel.run monitor)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import logging
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_WATCHLIST = ROOT / "watchlist.yaml"
DEFAULT_DB = ROOT.parent / "patents" / "patents.db"
DEFAULT_WORK = ROOT.parent / "patents" / "work"
DIGEST_DIR = ROOT / "digests"


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_watchlist(args: argparse.Namespace) -> None:
    from .watchlist import load_watchlist, WatchlistError
    try:
        wl = load_watchlist(args.watchlist)
    except WatchlistError as e:
        print(f"INVALID: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"OK: {args.watchlist}")
    print(f"  competitors : {len(wl.competitors)}")
    print(f"  targets     : {len(wl.targets)}")
    print(f"  chemotypes  : {len(wl.chemotypes)}")
    print(f"  jurisdictions: {wl.jurisdictions}")
    print(f"  lookback_days: {wl.lookback_days}  max/run: {wl.max_extract_per_run}")


def cmd_monitor(args: argparse.Namespace) -> None:
    from .monitor import run_monitor
    from .watchlist import load_watchlist, WatchlistError
    from .digest import render_digest

    try:
        wl = load_watchlist(args.watchlist)
    except WatchlistError as e:
        print(f"watchlist error: {e}", file=sys.stderr)
        sys.exit(1)

    res = run_monitor(
        wl,
        db_path=Path(args.db),
        work_dir=Path(args.work_dir),
        dry_run=args.dry_run,
        max_extract=args.max_extract,
        max_pages=args.max_pages,
    )
    print(f"\n=== monitor run #{res.run_id}"
          f"{' (dry-run)' if res.dry_run else ''} ===")
    print(f"  candidates : {res.candidates}")
    print(f"  new        : {res.new}")
    print(f"  extracted  : {res.extracted}")
    print(f"  failed     : {res.failed}")
    if res.new_hits[:15]:
        print("  new pubs:")
        for h in res.new_hits[:15]:
            cn = " [CN]" if h.country == "CN" else ""
            print(f"    {h.publication_number}{cn}  {h.watch_term}  "
                  f"{(h.title or '')[:60]}")
        if res.new > 15:
            print(f"    ... +{res.new - 15} more")

    if not args.no_digest:
        ext = "html" if args.html else "md"
        out = DIGEST_DIR / f"briefing_{_dt.date.today():%Y%m%d}.{ext}"
        path = render_digest(
            Path(args.db), res.run_id, out,
            fmt="html" if args.html else "md",
        )
        print(f"\n  digest: {path}")


def _resolve_run_id(db: Path, run_arg: str) -> int:
    with sqlite3.connect(db) as con:
        if run_arg == "latest":
            row = con.execute(
                "SELECT id FROM watch_runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                print("no watch runs yet", file=sys.stderr)
                sys.exit(1)
            return row[0]
        return int(run_arg)


def cmd_digest(args: argparse.Namespace) -> None:
    from .digest import render_digest
    db = Path(args.db)
    if not db.exists():
        print(f"no DB at {db}", file=sys.stderr)
        sys.exit(1)
    run_id = _resolve_run_id(db, args.run)
    fmt = "html" if args.html else "md"
    ext = "html" if args.html else "md"
    out = (Path(args.out) if args.out
           else DIGEST_DIR / f"briefing_run{run_id}.{ext}")
    path = render_digest(db, run_id, out, fmt=fmt)
    print(f"digest written: {path}")


def cmd_seen(args: argparse.Namespace) -> None:
    from ..store import patents_store as store
    db = Path(args.db)
    if not db.exists():
        print(f"no DB at {db}", file=sys.stderr)
        sys.exit(1)
    with store.connect(db) as con:
        rows = store.fetch_discovered(con, status=args.status)
    print(f"{len(rows)} discovered"
          f"{f' (status={args.status})' if args.status else ''}")
    for r in rows[:60]:
        cn = " [CN]" if r["country"] == "CN" else ""
        print(f"  {r['publication_number']:<18}{cn:<6} "
              f"{r['extract_status']:<10} {r['watch_term']}")
    if len(rows) > 60:
        print(f"  ... +{len(rows) - 60} more")


def _load_wl(path: str):
    from .watchlist import load_watchlist, WatchlistError
    try:
        return load_watchlist(path)
    except WatchlistError as e:
        print(f"watchlist error: {e}", file=sys.stderr)
        sys.exit(1)


def _print_corpus_result(res) -> None:
    print(f"\n=== {res.mode} run #{res.run_id}"
          f"{' (dry-run)' if res.dry_run else ''} ===")
    print(f"  cells (this run) : {res.cells_total}")
    print(f"  cells done       : {res.cells_done}")
    print(f"  cells failed     : {res.cells_failed}  "
          f"(retried next run)")
    print(f"  cells split→qtr  : {res.cells_split}")
    print(f"  newly discovered : {res.discovered_new}")
    print(f"  family members   : {res.family_members}")
    print(f"  extracted        : {res.extracted}")
    print(f"  extract failed   : {res.failed_extract}")


def cmd_bootstrap(args: argparse.Namespace) -> None:
    from .corpus import bootstrap
    from .digest import render_digest
    wl = _load_wl(args.watchlist)
    if args.since:
        wl.since_year = args.since
    if args.jurisdictions:
        wl.jurisdictions = [j.strip().upper()
                            for j in args.jurisdictions.split(",")]
    res = bootstrap(
        wl, db_path=Path(args.db), work_dir=Path(args.work_dir),
        budget=args.budget, dry_run=args.dry_run,
    )
    _print_corpus_result(res)
    if not args.no_digest and not args.dry_run:
        out = DIGEST_DIR / f"briefing_{_dt.date.today():%Y%m%d}.html"
        print(f"\n  digest: {render_digest(Path(args.db), res.run_id, out, fmt='html')}")


def cmd_refresh(args: argparse.Namespace) -> None:
    from .corpus import refresh
    from .digest import render_digest
    wl = _load_wl(args.watchlist)
    res = refresh(
        wl, db_path=Path(args.db), work_dir=Path(args.work_dir),
        budget=args.budget, dry_run=args.dry_run,
    )
    _print_corpus_result(res)
    if not args.no_digest and not args.dry_run:
        out = DIGEST_DIR / f"briefing_{_dt.date.today():%Y%m%d}.html"
        print(f"\n  digest: {render_digest(Path(args.db), res.run_id, out, fmt='html')}")


def cmd_corpus_status(args: argparse.Namespace) -> None:
    from ..store import patents_store as store
    db = Path(args.db)
    if not db.exists():
        print(f"no DB at {db}", file=sys.stderr)
        sys.exit(1)
    with store.connect(db) as con:
        grid = store.cursor_summary(con)
        fam = con.execute(
            "SELECT COUNT(DISTINCT family_key) f, COUNT(*) m "
            "FROM patent_family"
        ).fetchone()
        disc = con.execute(
            "SELECT extract_status, COUNT(*) n FROM discovered "
            "GROUP BY extract_status"
        ).fetchall()
    if not grid:
        print("no crawl cursor yet — run `bootstrap` first")
        return
    print(f"{'seed':<26}{'kind':<11}{'jur':<4}"
          f"{'done':>5}{'pend':>5}{'fail':>5}  watermark")
    for r in grid:
        print(f"{(r['seed'] or '')[:25]:<26}{r['seed_kind']:<11}"
              f"{r['jurisdiction']:<4}{r['done'] or 0:>5}"
              f"{r['pending'] or 0:>5}{r['failed'] or 0:>5}  "
              f"{r['watermark'] or '—'}")
    print(f"\nfamilies: {fam['f']} groups / {fam['m']} members")
    print("discovered: " + ", ".join(
        f"{d['extract_status']}={d['n']}" for d in disc) or "none")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="extractor.intel", description="Patent CI")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--db", default=str(DEFAULT_DB))
    p.add_argument("--work-dir", default=str(DEFAULT_WORK))
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("monitor", help="Crawl watchlist + extract new + digest")
    sp.add_argument("--watchlist", default=str(DEFAULT_WATCHLIST))
    sp.add_argument("--dry-run", action="store_true",
                    help="Crawl + record only; no PDF download / extraction")
    sp.add_argument("--max-extract", type=int, default=None,
                    help="Override watchlist max_extract_per_run")
    sp.add_argument("--max-pages", type=int, default=3,
                    help="Google search pages per term (default 3)")
    sp.add_argument("--no-digest", action="store_true")
    sp.add_argument("--html", action="store_true",
                    help="Emit the auto-digest as styled HTML (default Markdown)")

    sp = sub.add_parser("digest", help="Render the briefing for a run")
    sp.add_argument("--run", default="latest", help="'latest' or a run id")
    sp.add_argument("--out", default=None)
    sp.add_argument("--html", action="store_true")

    sp = sub.add_parser("watchlist", help="Validate / show the watchlist")
    sp.add_argument("--watchlist", default=str(DEFAULT_WATCHLIST))
    sp.add_argument("--validate", action="store_true")

    sp = sub.add_parser("seen", help="List discovered publications")
    sp.add_argument("--status", default=None,
                    choices=["pending", "extracted", "failed", "skipped"])

    sp = sub.add_parser(
        "bootstrap",
        help="Resumable historical corpus build (per seed×juris×year)",
    )
    sp.add_argument("--watchlist", default=str(DEFAULT_WATCHLIST))
    sp.add_argument("--since", type=int, default=None,
                    help="Override watchlist since_year (e.g. 2015)")
    sp.add_argument("--jurisdictions", default=None,
                    help="Comma list override, e.g. US,EP,CN")
    sp.add_argument("--budget", type=int, default=25,
                    help="Max extractions this run (rest stay pending)")
    sp.add_argument("--dry-run", action="store_true",
                    help="Enumerate + crawl + record only; no extraction")
    sp.add_argument("--no-digest", action="store_true")

    sp = sub.add_parser(
        "refresh", help="Incremental forward delta (watermark→today)",
    )
    sp.add_argument("--watchlist", default=str(DEFAULT_WATCHLIST))
    sp.add_argument("--budget", type=int, default=25)
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--no-digest", action="store_true")

    sub.add_parser(
        "corpus-status",
        help="Cursor coverage grid: cells done/pending/failed + families",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    {
        "monitor": cmd_monitor,
        "digest": cmd_digest,
        "watchlist": cmd_watchlist,
        "seen": cmd_seen,
        "bootstrap": cmd_bootstrap,
        "refresh": cmd_refresh,
        "corpus-status": cmd_corpus_status,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
