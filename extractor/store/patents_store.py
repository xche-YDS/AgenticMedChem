"""Patent SQLite store — thin wrapper over the patents_schema.sql DB.

Re-exports every helper from `sqlite_store` (the patent schema keeps the
same table/column names for shared tables) and adds:

  - init_patents_db / upsert_patent — patent-specific paper row
  - insert_markush_definition — genus capture from claim 1
  - insert_glue_component — molecular-glue decomposition
  - insert_compounds_bulk / insert_assays_bulk — executemany batch inserts
    for the patent case where a single example table can produce 100+ rows
"""
from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Iterable

from . import sqlite_store
# Re-export so callers can `from .patents_store import insert_compound, ...`
from .sqlite_store import (  # noqa: F401
    connect,
    insert_scaffold,
    insert_compound,
    insert_assay,
    insert_reaction,
    insert_joined_reaction,
    insert_adme_property,
    insert_sar_note,
    insert_protac_component,
    insert_target,
    insert_review_flag,
    set_paper_status,
    fetch_compounds,
    fetch_assays,
    fetch_reactions,
    fetch_adme_properties,
)

logger = logging.getLogger(__name__)

PATENTS_SCHEMA_PATH = Path(__file__).parent / "patents_schema.sql"


def init_patents_db(db_path: Path) -> None:
    """Create patents.db (if missing) and apply patents_schema.sql."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = PATENTS_SCHEMA_PATH.read_text()
    with sqlite3.connect(db_path) as con:
        con.executescript(schema_sql)
    logger.info("patents schema applied to %s", db_path)


# ---------- patent paper row ----------

def upsert_patent(
    con: sqlite3.Connection,
    filename: str,
    *,
    publication_number: str | None = None,
    kind_code: str | None = None,
    publication_date: str | None = None,
    priority_date: str | None = None,
    assignee: str | None = None,
    family_id: str | None = None,
    inventor_names: list[str] | None = None,
    cpc_codes: list[str] | None = None,
    title: str | None = None,
    n_pages: int | None = None,
) -> int:
    """Insert or update a patent by `publication_number` (preferred) or
    `filename`. Returns the papers.id row id.
    """
    inv_json = json.dumps(inventor_names) if inventor_names is not None else None
    cpc_json = json.dumps(cpc_codes) if cpc_codes is not None else None

    # Match priority: publication_number > filename
    row = None
    if publication_number:
        row = con.execute(
            "SELECT id FROM papers WHERE publication_number = ?",
            (publication_number,),
        ).fetchone()
    if row is None:
        row = con.execute(
            "SELECT id FROM papers WHERE filename = ?", (filename,)
        ).fetchone()

    if row is None:
        cur = con.execute(
            """
            INSERT INTO papers
                (filename, publication_number, kind_code, publication_date,
                 priority_date, assignee, family_id, inventor_names_json,
                 cpc_codes_json, title, n_pages)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename, publication_number, kind_code, publication_date,
                priority_date, assignee, family_id, inv_json, cpc_json,
                title, n_pages,
            ),
        )
        return cur.lastrowid

    pid = row["id"]
    con.execute(
        """
        UPDATE papers SET
            filename            = COALESCE(?, filename),
            publication_number  = COALESCE(?, publication_number),
            kind_code           = COALESCE(?, kind_code),
            publication_date    = COALESCE(?, publication_date),
            priority_date       = COALESCE(?, priority_date),
            assignee            = COALESCE(?, assignee),
            family_id           = COALESCE(?, family_id),
            inventor_names_json = COALESCE(?, inventor_names_json),
            cpc_codes_json      = COALESCE(?, cpc_codes_json),
            title               = COALESCE(?, title),
            n_pages             = COALESCE(?, n_pages),
            updated_at          = CURRENT_TIMESTAMP
        WHERE id = ?
        """,
        (
            filename, publication_number, kind_code, publication_date,
            priority_date, assignee, family_id, inv_json, cpc_json,
            title, n_pages, pid,
        ),
    )
    return pid


# ---------- markush_definitions ----------

def insert_markush_definition(
    con: sqlite3.Connection,
    paper_id: int,
    *,
    claim_number: str | None = None,
    scaffold_smiles: str | None = None,
    r_groups: list[dict] | None = None,
    source_page: int | None = None,
    notes: str | None = None,
) -> int:
    cur = con.execute(
        """
        INSERT INTO markush_definitions
            (paper_id, claim_number, scaffold_smiles, r_groups_json,
             source_page, notes)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            paper_id, claim_number, scaffold_smiles,
            json.dumps(r_groups or []), source_page, notes,
        ),
    )
    return cur.lastrowid


# ---------- glue_components ----------

def insert_glue_component(
    con: sqlite3.Connection,
    paper_id: int,
    compound_id: str,
    *,
    compound_fk: int | None = None,
    full_smiles: str | None = None,
    e3_ligase: str | None = None,
    e3_binding_motif_smiles: str | None = None,
    neo_substrate: str | None = None,
    binary_kd_e3_nm: float | None = None,
    ternary_kd_nm: float | None = None,
    dc50_nm: float | None = None,
    dmax_pct: float | None = None,
    page_num: int | None = None,
    notes: str | None = None,
) -> int:
    cur = con.execute(
        """
        INSERT INTO glue_components
            (paper_id, compound_fk, compound_id, full_smiles,
             e3_ligase, e3_binding_motif_smiles, neo_substrate,
             binary_kd_e3_nm, ternary_kd_nm, dc50_nm, dmax_pct,
             page_num, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper_id, compound_fk, compound_id, full_smiles,
            e3_ligase, e3_binding_motif_smiles, neo_substrate,
            binary_kd_e3_nm, ternary_kd_nm, dc50_nm, dmax_pct,
            page_num, notes,
        ),
    )
    return cur.lastrowid


# ---------- bulk inserts (patents often produce 100+ example rows) ----------

def insert_compounds_bulk(
    con: sqlite3.Connection,
    paper_id: int,
    rows: Iterable[dict],
) -> None:
    """Batch insert (or ignore) compound rows.

    Each `row` is a dict matching the keyword args of `insert_compound`.
    """
    payload = []
    for r in rows:
        rgroups = r.get("r_groups")
        payload.append((
            paper_id,
            r["compound_id"],
            r.get("label_raw"),
            r.get("canonical_smiles"),
            r.get("scaffold_id"),
            json.dumps(rgroups) if rgroups is not None else None,
            r.get("source"),
            r.get("page_num"),
            r.get("notes"),
        ))
    if not payload:
        return
    con.executemany(
        """
        INSERT OR IGNORE INTO compounds
            (paper_id, compound_id, label_raw, canonical_smiles, scaffold_id,
             r_groups_json, source, page_num, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        payload,
    )


def insert_assays_bulk(
    con: sqlite3.Connection,
    paper_id: int,
    rows: Iterable[dict],
) -> None:
    """Batch insert assay rows. Each `row` dict matches `insert_assay` kwargs."""
    payload = []
    for r in rows:
        payload.append((
            paper_id,
            r.get("compound_fk"),
            r["compound_id"],
            r.get("assay_name"),
            r.get("target"),
            r.get("readout_type"),
            r.get("value"),
            r.get("unit"),
            r.get("concentration"),
            r.get("conditions"),
            r.get("assay_type"),
            r.get("cell_line"),
            r.get("assay_format"),
            r.get("page_num"),
            r.get("notes"),
        ))
    if not payload:
        return
    con.executemany(
        """
        INSERT INTO assays
            (paper_id, compound_fk, compound_id, assay_name, target,
             readout_type, value, unit, concentration, conditions,
             assay_type, cell_line, assay_format, page_num, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        payload,
    )


# ---------- read helpers ----------

def fetch_patent(con: sqlite3.Connection, publication_number: str) -> dict | None:
    row = con.execute(
        "SELECT * FROM papers WHERE publication_number = ?",
        (publication_number,),
    ).fetchone()
    return dict(row) if row else None


def fetch_markush_definitions(con: sqlite3.Connection, paper_id: int) -> list[dict]:
    rows = con.execute(
        "SELECT * FROM markush_definitions WHERE paper_id = ? ORDER BY id",
        (paper_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def fetch_glue_components(con: sqlite3.Connection, paper_id: int) -> list[dict]:
    rows = con.execute(
        "SELECT * FROM glue_components WHERE paper_id = ? ORDER BY compound_id",
        (paper_id,),
    ).fetchall()
    return [dict(r) for r in rows]


# ---------- competitive-intelligence: discovered + watch_runs ----------

def is_discovered(con: sqlite3.Connection, publication_number: str) -> bool:
    """True if this pub is already in the seen-set."""
    return con.execute(
        "SELECT 1 FROM discovered WHERE publication_number = ?",
        (publication_number,),
    ).fetchone() is not None


def insert_discovered(
    con: sqlite3.Connection,
    publication_number: str,
    *,
    watch_term: str | None = None,
    watch_kind: str | None = None,
    source: str | None = None,
    country: str | None = None,
    title: str | None = None,
    priority_date: str | None = None,
    run_id: int | None = None,
    notes: str | None = None,
) -> int:
    """Insert a newly-seen pub. INSERT OR IGNORE on the UNIQUE pub number,
    so concurrent/duplicate sightings are harmless. Returns the row id.
    """
    con.execute(
        """
        INSERT OR IGNORE INTO discovered
            (publication_number, watch_term, watch_kind, source, country,
             title, priority_date, run_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (publication_number, watch_term, watch_kind, source, country,
         title, priority_date, run_id),
    )
    row = con.execute(
        "SELECT id FROM discovered WHERE publication_number = ?",
        (publication_number,),
    ).fetchone()
    return row["id"]


def set_discovered_status(
    con: sqlite3.Connection,
    publication_number: str,
    status: str,
    *,
    paper_id: int | None = None,
    notes: str | None = None,
) -> None:
    if status not in ("pending", "extracted", "failed", "skipped"):
        raise ValueError(f"bad extract_status: {status!r}")
    con.execute(
        """
        UPDATE discovered
        SET extract_status = ?,
            extracted_at = CASE WHEN ? = 'extracted'
                                THEN CURRENT_TIMESTAMP ELSE extracted_at END,
            paper_id = COALESCE(?, paper_id),
            notes = COALESCE(?, notes)
        WHERE publication_number = ?
        """,
        (status, status, paper_id, notes, publication_number),
    )


def fetch_discovered(
    con: sqlite3.Connection,
    *,
    status: str | None = None,
    run_id: int | None = None,
) -> list[dict]:
    q = "SELECT * FROM discovered"
    clauses, args = [], []
    if status:
        clauses.append("extract_status = ?")
        args.append(status)
    if run_id is not None:
        clauses.append("run_id = ?")
        args.append(run_id)
    if clauses:
        q += " WHERE " + " AND ".join(clauses)
    q += " ORDER BY first_seen DESC, id DESC"
    return [dict(r) for r in con.execute(q, args).fetchall()]


def start_watch_run(con: sqlite3.Connection, *, dry_run: bool = False) -> int:
    cur = con.execute(
        "INSERT INTO watch_runs (dry_run) VALUES (?)", (1 if dry_run else 0,)
    )
    return cur.lastrowid


def finish_watch_run(
    con: sqlite3.Connection,
    run_id: int,
    *,
    n_candidates: int,
    n_new: int,
    n_extracted: int,
    digest_path: str | None = None,
    notes: str | None = None,
) -> None:
    con.execute(
        """
        UPDATE watch_runs
        SET finished_at = CURRENT_TIMESTAMP,
            n_candidates = ?, n_new = ?, n_extracted = ?,
            digest_path = ?, notes = ?
        WHERE id = ?
        """,
        (n_candidates, n_new, n_extracted, digest_path, notes, run_id),
    )


def fetch_watch_runs(con: sqlite3.Connection, *, limit: int = 10) -> list[dict]:
    rows = con.execute(
        "SELECT * FROM watch_runs ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


def latest_finished_run(
    con: sqlite3.Connection, *, before_run_id: int | None = None
) -> dict | None:
    q = "SELECT * FROM watch_runs WHERE finished_at IS NOT NULL"
    args: list = []
    if before_run_id is not None:
        q += " AND id < ?"
        args.append(before_run_id)
    q += " ORDER BY id DESC LIMIT 1"
    row = con.execute(q, args).fetchone()
    return dict(row) if row else None


# ---------- corpus build: crawl_cursor + patent_family ----------

def upsert_cursor_cell(
    con: sqlite3.Connection,
    *,
    seed: str,
    seed_kind: str,
    jurisdiction: str,
    window_start: str,
    window_end: str,
) -> int:
    """Insert a cursor cell if absent. Existing cells keep their status
    (idempotent re-enumeration). Returns the cell id.
    """
    con.execute(
        """
        INSERT OR IGNORE INTO crawl_cursor
            (seed, seed_kind, jurisdiction, window_start, window_end)
        VALUES (?, ?, ?, ?, ?)
        """,
        (seed, seed_kind, jurisdiction, window_start, window_end),
    )
    row = con.execute(
        """
        SELECT id FROM crawl_cursor
        WHERE seed=? AND seed_kind=? AND jurisdiction=?
          AND window_start=? AND window_end=?
        """,
        (seed, seed_kind, jurisdiction, window_start, window_end),
    ).fetchone()
    return row["id"]


def pending_cursor_cells(
    con: sqlite3.Connection, *, include_failed: bool = True
) -> list[dict]:
    statuses = ("pending", "failed") if include_failed else ("pending",)
    qmarks = ",".join("?" * len(statuses))
    rows = con.execute(
        f"""
        SELECT * FROM crawl_cursor
        WHERE status IN ({qmarks})
        ORDER BY seed_kind, seed, jurisdiction, window_start
        """,
        statuses,
    ).fetchall()
    return [dict(r) for r in rows]


def mark_cursor(
    con: sqlite3.Connection,
    cell_id: int,
    status: str,
    *,
    n_found: int | None = None,
    run_id: int | None = None,
) -> None:
    if status not in ("pending", "done", "failed"):
        raise ValueError(f"bad cursor status: {status!r}")
    con.execute(
        """
        UPDATE crawl_cursor
        SET status = ?,
            n_found = COALESCE(?, n_found),
            last_run_id = COALESCE(?, last_run_id),
            updated_at = CURRENT_TIMESTAMP
        WHERE id = ?
        """,
        (status, n_found, run_id, cell_id),
    )


def cursor_watermark(
    con: sqlite3.Connection,
    *,
    seed: str,
    seed_kind: str,
    jurisdiction: str,
) -> str | None:
    """Latest window_end among `done` cells for this seed×juris — the
    high-water mark `refresh` crawls forward from. None if never built.
    """
    row = con.execute(
        """
        SELECT MAX(window_end) AS wm FROM crawl_cursor
        WHERE seed=? AND seed_kind=? AND jurisdiction=? AND status='done'
        """,
        (seed, seed_kind, jurisdiction),
    ).fetchone()
    return row["wm"] if row and row["wm"] else None


def cursor_summary(con: sqlite3.Connection) -> list[dict]:
    """Per seed×kind×jurisdiction coverage grid for `corpus-status`."""
    rows = con.execute(
        """
        SELECT seed, seed_kind, jurisdiction,
               SUM(status='done')    AS done,
               SUM(status='pending') AS pending,
               SUM(status='failed')  AS failed,
               MIN(window_start)     AS earliest,
               MAX(CASE WHEN status='done' THEN window_end END) AS watermark
        FROM crawl_cursor
        GROUP BY seed, seed_kind, jurisdiction
        ORDER BY seed_kind, seed, jurisdiction
        """
    ).fetchall()
    return [dict(r) for r in rows]


def insert_family_member(
    con: sqlite3.Connection,
    *,
    family_key: str,
    publication_number: str,
    country: str | None = None,
    relation: str = "also_published_as",
    discovered_via: str | None = None,
) -> None:
    con.execute(
        """
        INSERT OR IGNORE INTO patent_family
            (family_key, publication_number, country, relation, discovered_via)
        VALUES (?, ?, ?, ?, ?)
        """,
        (family_key, publication_number, country, relation, discovered_via),
    )


def family_members(con: sqlite3.Connection, family_key: str) -> list[dict]:
    rows = con.execute(
        "SELECT * FROM patent_family WHERE family_key=? ORDER BY country",
        (family_key,),
    ).fetchall()
    return [dict(r) for r in rows]


def family_key_for(con: sqlite3.Connection, publication_number: str) -> str | None:
    row = con.execute(
        "SELECT family_key FROM patent_family WHERE publication_number=?",
        (publication_number,),
    ).fetchone()
    return row["family_key"] if row else None
