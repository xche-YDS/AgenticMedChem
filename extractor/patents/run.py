#!/usr/bin/env python3
"""MedChem patent extractor CLI.

Usage:
    python -m extractor.patents.run init-db
    python -m extractor.patents.run fetch WO2024123456
    python -m extractor.patents.run extract WO2024123456
    python -m extractor.patents.run extract --pdf path/to/local.pdf
    python -m extractor.patents.run extract-list patents.txt
    python -m extractor.patents.run status
    python -m extractor.patents.run quota
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB = DEFAULT_ROOT / "patents.db"
DEFAULT_WORK = DEFAULT_ROOT / "work"
DEFAULT_RESULTS = DEFAULT_ROOT / "results"
DEFAULT_PDF_CACHE = DEFAULT_ROOT / "cache"


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_init_db(args: argparse.Namespace) -> None:
    from ..store import patents_store
    patents_store.init_patents_db(Path(args.db))
    print(f"patents DB initialized at {args.db}")


def cmd_fetch(args: argparse.Namespace) -> None:
    from .fetcher import fetch_biblio_summary_auto, fetch_patent_pdf
    pdf = fetch_patent_pdf(
        args.number, cache_dir=Path(args.cache_dir), backend=args.backend,
    )
    print(f"PDF: {pdf} ({pdf.stat().st_size / 1e6:.1f} MB)")
    try:
        b = fetch_biblio_summary_auto(args.number)
        print(
            f"  pub: {b.get('publication_number')}  date: {b.get('publication_date')}"
            f"\n  title: {b.get('title')}"
            f"\n  assignee: {b.get('assignee')}"
        )
    except Exception as e:
        print(f"  biblio fetch failed: {e}", file=sys.stderr)


def cmd_extract(args: argparse.Namespace) -> None:
    from .pipeline import extract_patent

    pdf = Path(args.pdf) if args.pdf else None
    number = args.number
    if not pdf and not number:
        print("provide either positional <number> or --pdf <path>", file=sys.stderr)
        sys.exit(1)

    result = extract_patent(
        pdf_path=pdf,
        publication_number=number,
        db_path=Path(args.db),
        work_dir=Path(args.work_dir),
        result_dir=Path(args.results_dir),
        fetch_biblio_meta=not args.no_biblio,
    )
    _print_result(result)


def cmd_fetch_list(args: argparse.Namespace) -> None:
    """Bulk-download PDFs for a list of publication numbers.

    No extraction — just populates the PDF cache so subsequent extracts
    skip the fetch step. Useful for moving Google Patents traffic to a
    short, observable window before queueing the (slow) extraction.
    """
    from .fetcher import fetch_patent_pdf, GooglePatentsError, OPSError

    list_path = Path(args.list_file)
    numbers: list[str] = []
    for raw in list_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        first = line.split()[0].strip()
        if first:
            numbers.append(first)
    print(f"fetching {len(numbers)} PDFs from {list_path}")

    cache_dir = Path(args.cache_dir)
    ok = skipped = failed = 0
    total_mb = 0.0
    for i, n in enumerate(numbers, 1):
        try:
            pdf = fetch_patent_pdf(n, cache_dir=cache_dir)
            size_mb = pdf.stat().st_size / 1e6
            total_mb += size_mb
            if pdf.stat().st_mtime > Path(list_path).stat().st_mtime - 86400:
                ok += 1
                print(f"  [{i:3d}/{len(numbers)}] {n}  ok  ({size_mb:.1f} MB)")
            else:
                skipped += 1
                print(f"  [{i:3d}/{len(numbers)}] {n}  cached")
        except (GooglePatentsError, OPSError, Exception) as e:
            failed += 1
            print(f"  [{i:3d}/{len(numbers)}] {n}  FAILED: {e}", file=sys.stderr)
    print(
        f"\n=== fetch done: {ok} fetched + {skipped} cached + {failed} failed; "
        f"~{total_mb:.0f} MB on disk in {cache_dir} ==="
    )


def cmd_extract_list(args: argparse.Namespace) -> None:
    from .pipeline import extract_patent, load_result_json

    list_path = Path(args.list_file)
    numbers: list[str] = []
    for raw in list_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        # Allow "WO123  # comment" — take first whitespace-separated token
        first = line.split()[0].strip()
        if first:
            numbers.append(first)
    print(f"processing {len(numbers)} patents from {list_path}")

    extracted = cached = failed = 0
    for n in numbers:
        # Check cache first
        cached_path = Path(args.results_dir) / f"{n}.json"
        if not cached_path.exists():
            from .fetcher import parse_number
            try:
                pn = parse_number(n)
                cached_path = Path(args.results_dir) / f"{pn.epodoc}.json"
            except ValueError:
                pass
        if load_result_json(cached_path) is not None:
            print(f"--- {n} [CACHED]")
            cached += 1
            continue

        print(f"\n--- {n}")
        try:
            result = extract_patent(
                publication_number=n,
                db_path=Path(args.db),
                work_dir=Path(args.work_dir),
                result_dir=Path(args.results_dir),
                fetch_biblio_meta=True,
            )
            _print_result(result)
            extracted += 1
        except Exception as e:
            print(f"  FAILED: {e}", file=sys.stderr)
            failed += 1

    print(
        f"\n=== Done: {extracted} extracted, {cached} cached, {failed} failed ==="
    )


def cmd_status(args: argparse.Namespace) -> None:
    import sqlite3
    db = Path(args.db)
    if not db.exists():
        print(f"no DB at {db}")
        return
    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT status, COUNT(*) as n FROM papers GROUP BY status"
        ).fetchall()
        total = con.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        print(f"patents: {total}")
        for r in rows:
            print(f"  {r['status']:10s} {r['n']}")
        for tbl in (
            "compounds", "assays", "markush_definitions", "glue_components",
            "targets", "review_flags",
        ):
            n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            print(f"  {tbl:22s} {n}")


def cmd_quota(args: argparse.Namespace) -> None:
    from .fetcher import quota_status
    q = quota_status()
    print(
        f"OPS weekly quota: {q['bytes_used'] / 1e6:.1f} MB "
        f"/ {q['bytes_limit'] / 1e9:.1f} GB ({q['used_pct']}%)"
    )


def cmd_discover(args: argparse.Namespace) -> None:
    """Scrape Google Patents for publication numbers by assignee.

    Writes a text list (one publication number per line, plus comment
    lines with title + date for human review) to `--out`, and a parallel
    `--out.json` with the full hit dicts (PDF URL, dates, etc.). The list
    is meant to be reviewed/edited before being fed to `extract-list`.
    """
    import json as _json
    from .fetcher import search_assignee_publications

    assignees: list[str] = args.assignee
    query: str = args.query
    max_pages: int = args.max_pages

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_path.with_suffix(out_path.suffix + ".json")

    by_assignee: dict[str, list[dict]] = {}
    global_seen: set[str] = set()
    for a in assignees:
        print(f"\n=== {a} ===", file=sys.stderr)
        try:
            hits = search_assignee_publications(
                a, query=query, max_pages=max_pages,
            )
        except Exception as e:
            print(f"  search failed: {e}", file=sys.stderr)
            hits = []
        unique = [h for h in hits if h["publication_number"] not in global_seen]
        global_seen.update(h["publication_number"] for h in unique)
        by_assignee[a] = unique
        print(f"  {len(unique)} new (of {len(hits)} hits)", file=sys.stderr)
        for h in unique[:5]:
            print(
                f"    {h['publication_number']}  {h.get('priority_date') or '?'}  "
                f"{(h.get('title') or '')[:80]}",
                file=sys.stderr,
            )
        if len(unique) > 5:
            print(f"    ... +{len(unique) - 5} more", file=sys.stderr)

    # Text list
    lines: list[str] = [f"# Generated by discover; query={query!r}"]
    for a, hits in by_assignee.items():
        lines.append(f"# --- {a} ({len(hits)}) ---")
        for h in hits:
            title = (h.get("title") or "").replace("\n", " ")[:100]
            date = h.get("priority_date") or h.get("publication_date") or "?"
            lines.append(f"{h['publication_number']}  # {date}  {title}")
    out_path.write_text("\n".join(lines) + "\n")

    # JSON parallel file
    json_path.write_text(
        _json.dumps(by_assignee, ensure_ascii=False, indent=2)
    )

    print(
        f"\nwrote {len(global_seen)} unique publication numbers to {out_path}\n"
        f"  (full metadata: {json_path})",
        file=sys.stderr,
    )


def _print_result(result) -> None:
    print(f"\n=== {result.filename} (paper_id={result.paper_id}) ===")
    print(f"  pub:           {result.publication_number}")
    print(f"  scaffolds:     {len(result.mol.scaffolds)}")
    print(f"  compounds:     {len(result.mol.compounds)}")
    print(f"  assays:        {len(result.bio.assays)}")
    print(f"  markush_defs:  {len(result.genus.definitions)}")
    print(f"  glue_components: {len(result.glue.components)}")
    print(f"  targets:       {len(result.target.targets)}")
    print(f"  review_flags:  {len(result.review.flags)}")
    if result.errors:
        print(f"  errors:        {len(result.errors)}")
        for e in result.errors:
            print(f"    - {e}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="extractor.patents", description="Patent extractor",
    )
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--db", default=str(DEFAULT_DB))
    p.add_argument("--work-dir", default=str(DEFAULT_WORK))
    p.add_argument("--results-dir", default=str(DEFAULT_RESULTS))
    p.add_argument("--cache-dir", default=str(DEFAULT_PDF_CACHE))

    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="Create/upgrade the patents SQLite DB")

    sp = sub.add_parser("fetch", help="Download a patent PDF + biblio")
    sp.add_argument("number", help="Publication number, e.g. WO2024123456")
    sp.add_argument(
        "--backend", default="auto", choices=["auto", "ops", "google"],
        help="Source for the PDF/biblio. 'auto' uses OPS if creds set, "
             "else Google Patents.",
    )

    sp = sub.add_parser("extract", help="Extract one patent")
    sp.add_argument("number", nargs="?", default=None)
    sp.add_argument("--pdf", default=None, help="Local PDF path (skip fetch)")
    sp.add_argument("--no-biblio", action="store_true",
                    help="Skip OPS biblio fetch (offline mode)")

    sp = sub.add_parser(
        "fetch-list",
        help="Bulk-download PDFs for a list (no extraction)",
    )
    sp.add_argument("list_file", help="Text file, one publication number per line")

    sp = sub.add_parser("extract-list", help="Extract a list of patent numbers")
    sp.add_argument("list_file", help="Text file, one publication number per line")

    sub.add_parser("status", help="Print DB summary")
    sub.add_parser("quota", help="Show OPS weekly quota usage")

    sp = sub.add_parser(
        "discover",
        help="Scrape Google Patents by assignee to build a candidate list",
    )
    sp.add_argument(
        "--assignee", action="append", required=True,
        help="Assignee name (use multiple --assignee flags for several).",
    )
    sp.add_argument(
        "--query", default="molecular glue OR degrader OR degron",
        help="Extra keyword filter passed as the search 'q' parameter.",
    )
    sp.add_argument("--max-pages", type=int, default=5)
    sp.add_argument(
        "--out", default=str(DEFAULT_ROOT / "discovered.txt"),
        help="Output path for the publication-number list.",
    )

    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    dispatch = {
        "init-db": cmd_init_db,
        "fetch": cmd_fetch,
        "fetch-list": cmd_fetch_list,
        "extract": cmd_extract,
        "extract-list": cmd_extract_list,
        "status": cmd_status,
        "quota": cmd_quota,
        "discover": cmd_discover,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
