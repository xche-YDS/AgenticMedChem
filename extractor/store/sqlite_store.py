"""Thin SQLite wrapper — just enough CRUD for the extractor pipeline.

Keeps cursors short-lived. All writes go through `insert_*` helpers that
return the new row id. Connections are context-managed.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def init_db(db_path: Path) -> None:
    """Create the DB file (if missing) and apply schema."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = SCHEMA_PATH.read_text()
    with sqlite3.connect(db_path) as con:
        con.executescript(schema_sql)
    logger.info("schema applied to %s", db_path)


@contextmanager
def connect(db_path: Path):
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


# ---------- papers ----------

def upsert_paper(
    con: sqlite3.Connection,
    filename: str,
    *,
    title: str | None = None,
    doi: str | None = None,
    year: int | None = None,
    journal: str | None = None,
    n_pages: int | None = None,
) -> int:
    """Insert or update by filename. Returns paper_id."""
    cur = con.execute("SELECT id FROM papers WHERE filename = ?", (filename,))
    row = cur.fetchone()
    if row is None:
        cur = con.execute(
            """
            INSERT INTO papers (filename, title, doi, year, journal, n_pages)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (filename, title, doi, year, journal, n_pages),
        )
        return cur.lastrowid
    pid = row["id"]
    con.execute(
        """
        UPDATE papers
        SET title = COALESCE(?, title),
            doi = COALESCE(?, doi),
            year = COALESCE(?, year),
            journal = COALESCE(?, journal),
            n_pages = COALESCE(?, n_pages),
            updated_at = CURRENT_TIMESTAMP
        WHERE id = ?
        """,
        (title, doi, year, journal, n_pages, pid),
    )
    return pid


def set_paper_status(con: sqlite3.Connection, paper_id: int, status: str) -> None:
    con.execute(
        "UPDATE papers SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
        (status, paper_id),
    )


# ---------- scaffolds ----------

def insert_scaffold(
    con: sqlite3.Connection,
    paper_id: int,
    source: str,
    *,
    scaffold_name: str | None = None,
    scaffold_smiles: str | None = None,
    r_group_labels: list[str] | None = None,
    page_num: int | None = None,
) -> int:
    cur = con.execute(
        """
        INSERT INTO scaffolds
            (paper_id, source, scaffold_name, scaffold_smiles, r_group_labels, page_num)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(paper_id, source) DO UPDATE SET
            scaffold_name = excluded.scaffold_name,
            scaffold_smiles = excluded.scaffold_smiles,
            r_group_labels = excluded.r_group_labels,
            page_num = excluded.page_num
        """,
        (
            paper_id,
            source,
            scaffold_name,
            scaffold_smiles,
            json.dumps(r_group_labels) if r_group_labels is not None else None,
            page_num,
        ),
    )
    # ON CONFLICT may not update lastrowid; re-fetch by unique key
    row = con.execute(
        "SELECT id FROM scaffolds WHERE paper_id = ? AND source = ?",
        (paper_id, source),
    ).fetchone()
    return row["id"]


# ---------- compounds ----------

def insert_compound(
    con: sqlite3.Connection,
    paper_id: int,
    compound_id: str,
    *,
    label_raw: str | None = None,
    canonical_smiles: str | None = None,
    scaffold_id: int | None = None,
    r_groups: dict[str, str] | None = None,
    source: str | None = None,
    page_num: int | None = None,
    notes: str | None = None,
) -> int:
    cur = con.execute(
        """
        INSERT OR IGNORE INTO compounds
            (paper_id, compound_id, label_raw, canonical_smiles, scaffold_id,
             r_groups_json, source, page_num, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper_id,
            compound_id,
            label_raw,
            canonical_smiles,
            scaffold_id,
            json.dumps(r_groups) if r_groups is not None else None,
            source,
            page_num,
            notes,
        ),
    )
    if cur.lastrowid:
        return cur.lastrowid
    row = con.execute(
        "SELECT id FROM compounds WHERE paper_id = ? AND compound_id = ?",
        (paper_id, compound_id),
    ).fetchone()
    return row["id"]


# ---------- assays ----------

def insert_assay(
    con: sqlite3.Connection,
    paper_id: int,
    compound_id: str,
    *,
    compound_fk: int | None = None,
    assay_name: str | None = None,
    target: str | None = None,
    readout_type: str | None = None,
    value: float | None = None,
    unit: str | None = None,
    concentration: str | None = None,
    conditions: str | None = None,
    assay_type: str | None = None,
    cell_line: str | None = None,
    assay_format: str | None = None,
    page_num: int | None = None,
    notes: str | None = None,
) -> int:
    cur = con.execute(
        """
        INSERT INTO assays
            (paper_id, compound_fk, compound_id, assay_name, target,
             readout_type, value, unit, concentration, conditions,
             assay_type, cell_line, assay_format, page_num, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper_id, compound_fk, compound_id, assay_name, target,
            readout_type, value, unit, concentration, conditions,
            assay_type, cell_line, assay_format, page_num, notes,
        ),
    )
    return cur.lastrowid


# ---------- reactions ----------

def insert_reaction(
    con: sqlite3.Connection,
    paper_id: int,
    level: int,
    *,
    scheme: str | None = None,
    step_label: str | None = None,
    reactant_smiles: str | None = None,
    product_smiles: str | None = None,
    reagents: str | None = None,
    solvent: str | None = None,
    temperature: str | None = None,
    time_text: str | None = None,
    yield_percent: float | None = None,
    page_num: int | None = None,
    notes: str | None = None,
) -> int:
    cur = con.execute(
        """
        INSERT INTO reactions
            (paper_id, scheme, step_label, level, reactant_smiles, product_smiles,
             reagents, solvent, temperature, time_text, yield_percent, page_num, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper_id, scheme, step_label, level, reactant_smiles, product_smiles,
            reagents, solvent, temperature, time_text, yield_percent, page_num, notes,
        ),
    )
    return cur.lastrowid


# ---------- joined_reactions ----------

def insert_joined_reaction(
    con: sqlite3.Connection,
    paper_id: int,
    *,
    scheme: str | None = None,
    step_label: str | None = None,
    reactant_smiles: str | None = None,
    product_smiles: str | None = None,
    reaction_smiles: str | None = None,
    reaction_class: str | None = None,
    reagents: str | None = None,
    reagent_smiles: str | None = None,
    catalyst: str | None = None,
    solvent: str | None = None,
    temperature: str | None = None,
    time_text: str | None = None,
    yield_percent: float | None = None,
    page_num: int | None = None,
) -> int:
    cur = con.execute(
        """
        INSERT OR REPLACE INTO joined_reactions
            (paper_id, scheme, step_label, reactant_smiles, product_smiles,
             reaction_smiles, reaction_class, reagents, reagent_smiles,
             catalyst, solvent, temperature, time_text, yield_percent, page_num)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper_id, scheme, step_label, reactant_smiles, product_smiles,
            reaction_smiles, reaction_class, reagents, reagent_smiles,
            catalyst, solvent, temperature, time_text, yield_percent, page_num,
        ),
    )
    return cur.lastrowid


# ---------- adme_properties ----------

def insert_adme_property(
    con: sqlite3.Connection,
    paper_id: int,
    compound_id: str,
    property_name: str,
    *,
    compound_fk: int | None = None,
    value: float | None = None,
    unit: str | None = None,
    species_or_system: str | None = None,
    route: str | None = None,
    dose: str | None = None,
    conditions: str | None = None,
    page_num: int | None = None,
    notes: str | None = None,
) -> int:
    cur = con.execute(
        """
        INSERT INTO adme_properties
            (paper_id, compound_fk, compound_id, property_name,
             value, unit, species_or_system, route, dose,
             conditions, page_num, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper_id, compound_fk, compound_id, property_name,
            value, unit, species_or_system, route, dose,
            conditions, page_num, notes,
        ),
    )
    return cur.lastrowid


# ---------- sar_notes ----------

def insert_sar_note(
    con: sqlite3.Connection,
    paper_id: int,
    change_description: str,
    target_context: str,
    *,
    from_compound_id: str | None = None,
    to_compound_id: str | None = None,
    effect: str | None = None,
    rationale: str | None = None,
    evidence_page: int | None = None,
    notes: str | None = None,
) -> int:
    if target_context not in ("true", "false", "mixed"):
        raise ValueError(f"bad target_context: {target_context!r}")
    cur = con.execute(
        """
        INSERT INTO sar_notes
            (paper_id, from_compound_id, to_compound_id, change_description,
             effect, target_context, rationale, evidence_page, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper_id, from_compound_id, to_compound_id, change_description,
            effect, target_context, rationale, evidence_page, notes,
        ),
    )
    return cur.lastrowid


# ---------- protac_components ----------

def insert_protac_component(
    con: sqlite3.Connection,
    paper_id: int,
    compound_id: str,
    *,
    compound_fk: int | None = None,
    full_smiles: str | None = None,
    warhead_smiles: str | None = None,
    linker_smiles: str | None = None,
    e3_ligand_smiles: str | None = None,
    e3_ligase: str | None = None,
    target: str | None = None,
    linker_type: str | None = None,
    linker_length: int | None = None,
    exit_vector_warhead: str | None = None,
    exit_vector_e3: str | None = None,
    dc50_nm: float | None = None,
    dmax_pct: float | None = None,
    page_num: int | None = None,
    notes: str | None = None,
) -> int:
    cur = con.execute(
        """
        INSERT INTO protac_components
            (paper_id, compound_fk, compound_id, full_smiles,
             warhead_smiles, linker_smiles, e3_ligand_smiles,
             e3_ligase, target, linker_type, linker_length,
             exit_vector_warhead, exit_vector_e3,
             dc50_nm, dmax_pct, page_num, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper_id, compound_fk, compound_id, full_smiles,
            warhead_smiles, linker_smiles, e3_ligand_smiles,
            e3_ligase, target, linker_type, linker_length,
            exit_vector_warhead, exit_vector_e3,
            dc50_nm, dmax_pct, page_num, notes,
        ),
    )
    return cur.lastrowid


# ---------- targets ----------

def insert_target(
    con: sqlite3.Connection,
    paper_id: int,
    gene_name: str,
    *,
    organism: str | None = None,
    uniprot_id: str | None = None,
    pdb_id: str | None = None,
    pdb_is_new: bool = False,
    protein_name: str | None = None,
    isoform_or_mutant: str | None = None,
    sequence_source: str | None = None,
    construct_range: str | None = None,
    notes: str | None = None,
    page_num: int | None = None,
) -> int:
    cur = con.execute(
        """
        INSERT INTO targets
            (paper_id, gene_name, organism, uniprot_id, pdb_id, pdb_is_new,
             protein_name, isoform_or_mutant, sequence_source, construct_range,
             notes, page_num)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            paper_id, gene_name, organism, uniprot_id, pdb_id,
            1 if pdb_is_new else 0,
            protein_name, isoform_or_mutant, sequence_source, construct_range,
            notes, page_num,
        ),
    )
    return cur.lastrowid


# ---------- review_flags ----------

def insert_review_flag(
    con: sqlite3.Connection,
    paper_id: int,
    table_name: str,
    severity: str,
    flag_type: str,
    description: str,
    *,
    row_id: int | None = None,
    suggested_fix: str | None = None,
) -> int:
    if severity not in ("low", "medium", "high"):
        raise ValueError(f"bad severity: {severity!r}")
    cur = con.execute(
        """
        INSERT INTO review_flags
            (paper_id, table_name, row_id, severity, flag_type, description, suggested_fix)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (paper_id, table_name, row_id, severity, flag_type, description, suggested_fix),
    )
    return cur.lastrowid


# ---------- read helpers ----------

def fetch_compounds(con: sqlite3.Connection, paper_id: int) -> list[dict]:
    rows = con.execute(
        "SELECT * FROM compounds WHERE paper_id = ? ORDER BY compound_id",
        (paper_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def fetch_assays(con: sqlite3.Connection, paper_id: int) -> list[dict]:
    rows = con.execute(
        "SELECT * FROM assays WHERE paper_id = ? ORDER BY compound_id",
        (paper_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def fetch_reactions(con: sqlite3.Connection, paper_id: int) -> list[dict]:
    rows = con.execute(
        "SELECT * FROM reactions WHERE paper_id = ? ORDER BY scheme, step_label",
        (paper_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def fetch_adme_properties(con: sqlite3.Connection, paper_id: int) -> list[dict]:
    rows = con.execute(
        "SELECT * FROM adme_properties WHERE paper_id = ? ORDER BY compound_id, property_name",
        (paper_id,),
    ).fetchall()
    return [dict(r) for r in rows]
