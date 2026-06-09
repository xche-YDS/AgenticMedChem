-- MedChem patent-extractor SQLite schema.
-- Clones extractor/store/schema.sql; the `papers` table is extended with
-- patent-specific bibliographic columns and two new tables are added:
-- `markush_definitions` (genus claim capture) and `glue_components`
-- (molecular-glue decomposition mirroring `protac_components`).
--
-- Table name `papers` is retained so the existing CRUD helpers in
-- sqlite_store.py work unchanged; semantically each row represents a
-- patent in this database.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS papers (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    filename            TEXT NOT NULL UNIQUE,
    -- Patent-specific bibliographic fields (NULL on journal-paper rows)
    publication_number  TEXT UNIQUE,                 -- 'WO2024123456A1'
    kind_code           TEXT,                        -- 'A1','A2','B1',...
    publication_date    TEXT,                        -- ISO date 'YYYY-MM-DD'
    priority_date       TEXT,                        -- ISO date
    assignee            TEXT,                        -- applicant / assignee
    family_id           TEXT,                        -- INPADOC family
    inventor_names_json TEXT,                        -- JSON list of names
    cpc_codes_json      TEXT,                        -- JSON list of CPC codes
    -- Shared fields
    title               TEXT,
    doi                 TEXT,
    year                INTEGER,
    journal             TEXT,
    n_pages             INTEGER,
    status              TEXT NOT NULL DEFAULT 'pending',  -- pending|extracted|reviewed|failed
    created_at          TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at          TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_papers_pubnum ON papers(publication_number);

CREATE TABLE IF NOT EXISTS scaffolds (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id         INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    source           TEXT NOT NULL,                -- 'ex','t1','t2','fig3','claim1'
    scaffold_name    TEXT,
    scaffold_smiles  TEXT,                         -- with [*:1],[*:2] attachment points
    r_group_labels   TEXT,                         -- JSON list: ['R1','R2']
    page_num         INTEGER,
    created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(paper_id, source)
);

CREATE TABLE IF NOT EXISTS compounds (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id          INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    compound_id       TEXT NOT NULL,               -- 'ex-1','ex-12','t1-2a'
    label_raw         TEXT,                        -- 'Example 1','I-12'
    canonical_smiles  TEXT,
    scaffold_id       INTEGER REFERENCES scaffolds(id) ON DELETE SET NULL,
    r_groups_json     TEXT,                        -- {'R1':'OC(C)C','R2':'c1ccncc1'}
    source            TEXT,
    page_num          INTEGER,
    notes             TEXT,
    created_at        TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(paper_id, compound_id)
);

CREATE INDEX IF NOT EXISTS idx_compounds_paper ON compounds(paper_id);
CREATE INDEX IF NOT EXISTS idx_compounds_smiles ON compounds(canonical_smiles);

CREATE TABLE IF NOT EXISTS assays (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id      INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    compound_fk   INTEGER REFERENCES compounds(id) ON DELETE CASCADE,
    compound_id   TEXT NOT NULL,
    assay_name    TEXT,
    target        TEXT,
    readout_type  TEXT,                            -- 'IC50','Kd','Ki','DC50','Dmax','EC50','%inhibition','ternary_Kd'
    value         REAL,
    unit          TEXT,
    concentration TEXT,
    conditions    TEXT,
    assay_type    TEXT,                            -- 'enzymatic','cell-based','binding','functional','ternary-binding'
    cell_line     TEXT,
    assay_format  TEXT,
    page_num      INTEGER,
    notes         TEXT
);

CREATE INDEX IF NOT EXISTS idx_assays_paper ON assays(paper_id);
CREATE INDEX IF NOT EXISTS idx_assays_cid ON assays(paper_id, compound_id);

CREATE TABLE IF NOT EXISTS reactions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id         INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    scheme           TEXT,
    step_label       TEXT,
    level            INTEGER NOT NULL,
    reactant_smiles  TEXT,
    product_smiles   TEXT,
    reagents         TEXT,
    solvent          TEXT,
    temperature      TEXT,
    time_text        TEXT,
    yield_percent    REAL,
    page_num         INTEGER,
    notes            TEXT
);

CREATE INDEX IF NOT EXISTS idx_reactions_paper ON reactions(paper_id);

CREATE TABLE IF NOT EXISTS joined_reactions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id         INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    scheme           TEXT,
    step_label       TEXT,
    reactant_smiles  TEXT,
    product_smiles   TEXT,
    reaction_smiles  TEXT,
    reaction_class   TEXT,
    reagents         TEXT,
    reagent_smiles   TEXT,
    catalyst         TEXT,
    solvent          TEXT,
    temperature      TEXT,
    time_text        TEXT,
    yield_percent    REAL,
    page_num         INTEGER,
    UNIQUE(paper_id, scheme, step_label)
);

CREATE INDEX IF NOT EXISTS idx_joined_reactions_paper ON joined_reactions(paper_id);
CREATE INDEX IF NOT EXISTS idx_joined_reactions_class ON joined_reactions(reaction_class);

CREATE TABLE IF NOT EXISTS adme_properties (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id          INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    compound_fk       INTEGER REFERENCES compounds(id) ON DELETE CASCADE,
    compound_id       TEXT NOT NULL,
    property_name     TEXT NOT NULL,
    value             REAL,
    unit              TEXT,
    species_or_system TEXT,
    route             TEXT,
    dose              TEXT,
    conditions        TEXT,
    page_num          INTEGER,
    notes             TEXT
);

CREATE INDEX IF NOT EXISTS idx_adme_paper ON adme_properties(paper_id);
CREATE INDEX IF NOT EXISTS idx_adme_cid ON adme_properties(paper_id, compound_id);

CREATE TABLE IF NOT EXISTS sar_notes (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id           INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    from_compound_id   TEXT,
    to_compound_id     TEXT,
    change_description TEXT NOT NULL,
    effect             TEXT,
    target_context     TEXT NOT NULL,
    rationale          TEXT,
    evidence_page      INTEGER,
    notes              TEXT
);

CREATE INDEX IF NOT EXISTS idx_sar_paper ON sar_notes(paper_id);

CREATE TABLE IF NOT EXISTS protac_components (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id            INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    compound_fk         INTEGER REFERENCES compounds(id) ON DELETE CASCADE,
    compound_id         TEXT NOT NULL,
    full_smiles         TEXT,
    warhead_smiles      TEXT,
    linker_smiles       TEXT,
    e3_ligand_smiles    TEXT,
    e3_ligase           TEXT,
    target              TEXT,
    linker_type         TEXT,
    linker_length       INTEGER,
    exit_vector_warhead TEXT,
    exit_vector_e3      TEXT,
    dc50_nm             REAL,
    dmax_pct            REAL,
    page_num            INTEGER,
    notes               TEXT,
    created_at          TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_protac_paper ON protac_components(paper_id);
CREATE INDEX IF NOT EXISTS idx_protac_linker_type ON protac_components(linker_type);
CREATE INDEX IF NOT EXISTS idx_protac_e3 ON protac_components(e3_ligase);

CREATE TABLE IF NOT EXISTS targets (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id           INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    gene_name          TEXT NOT NULL,
    organism           TEXT,
    uniprot_id         TEXT,
    pdb_id             TEXT,
    pdb_is_new         INTEGER NOT NULL DEFAULT 0,
    protein_name       TEXT,
    isoform_or_mutant  TEXT,
    sequence_source    TEXT,
    construct_range    TEXT,
    notes              TEXT,
    page_num           INTEGER,
    created_at         TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_targets_paper ON targets(paper_id);
CREATE INDEX IF NOT EXISTS idx_targets_pdb ON targets(pdb_id);
CREATE INDEX IF NOT EXISTS idx_targets_gene ON targets(gene_name);

CREATE TABLE IF NOT EXISTS review_flags (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id      INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    table_name    TEXT NOT NULL,
    row_id        INTEGER,
    severity      TEXT NOT NULL,
    flag_type     TEXT NOT NULL,
    description   TEXT NOT NULL,
    suggested_fix TEXT,
    resolved      INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_flags_paper ON review_flags(paper_id);

-- =========================================================================
-- Patent-specific additions
-- =========================================================================

-- Genus / Markush capture from claim 1 (or wherever the generic formula is
-- defined). We store the scaffold + R-group value lists verbatim — no
-- combinatorial enumeration. Examples live in `compounds` as usual.
CREATE TABLE IF NOT EXISTS markush_definitions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id         INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    claim_number     TEXT,                         -- '1','1a' or section ref
    scaffold_smiles  TEXT,                         -- with [*:1],[*:2],...
    r_groups_json    TEXT NOT NULL,                -- JSON list of
                                                   -- {label, definition_text, raw_text}
    source_page      INTEGER,
    notes            TEXT,
    created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_markush_paper ON markush_definitions(paper_id);

-- Molecular-glue decomposition. Unlike PROTACs, glues have no linker and
-- the whole molecule binds at the E3-neo-substrate interface. We still
-- record the identifiable E3-binder motif as a substructure when it's a
-- known scaffold (e.g., glutarimide for CRBN), plus ternary Kd and the
-- usual DC50/Dmax pair.
CREATE TABLE IF NOT EXISTS glue_components (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id                 INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    compound_fk              INTEGER REFERENCES compounds(id) ON DELETE CASCADE,
    compound_id              TEXT NOT NULL,
    full_smiles              TEXT,
    e3_ligase                TEXT,                 -- 'CRBN','DCAF15','DCAF16','KEAP1','RNF114',...
    e3_binding_motif_smiles  TEXT,                 -- substructure of full_smiles that binds E3
    neo_substrate            TEXT,                 -- 'IKZF1','IKZF3','GSPT1','CK1α','SALL4','BRD9',...
    binary_kd_e3_nm          REAL,                 -- Kd to E3 alone
    ternary_kd_nm            REAL,                 -- Kd of the ternary complex
    dc50_nm                  REAL,
    dmax_pct                 REAL,
    page_num                 INTEGER,
    notes                    TEXT,
    created_at               TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_glue_paper ON glue_components(paper_id);
CREATE INDEX IF NOT EXISTS idx_glue_e3 ON glue_components(e3_ligase);
CREATE INDEX IF NOT EXISTS idx_glue_neosub ON glue_components(neo_substrate);

-- =========================================================================
-- Competitive-intelligence layer (extractor/intel/)
-- =========================================================================

-- Every publication number the watch crawler has ever seen. Acts as the
-- idempotency seen-set: a pub already here is never re-extracted.
CREATE TABLE IF NOT EXISTS discovered (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    publication_number  TEXT NOT NULL UNIQUE,
    watch_term          TEXT,                  -- the matched watchlist entry
    watch_kind          TEXT,                  -- 'competitor'|'target'|'chemotype'
    source              TEXT,                  -- 'google'|'ops'
    country             TEXT,                  -- 'CN'|'US'|'WO'|'EP'|...
    title               TEXT,
    priority_date       TEXT,
    first_seen          TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    extract_status      TEXT NOT NULL DEFAULT 'pending', -- pending|extracted|failed|skipped
    extracted_at        TEXT,
    paper_id            INTEGER REFERENCES papers(id) ON DELETE SET NULL,
    run_id              INTEGER,               -- watch_runs.id that first saw it
    notes               TEXT
);

CREATE INDEX IF NOT EXISTS idx_discovered_status ON discovered(extract_status);
CREATE INDEX IF NOT EXISTS idx_discovered_country ON discovered(country);
CREATE INDEX IF NOT EXISTS idx_discovered_run ON discovered(run_id);

-- One row per `monitor` invocation. Drives the digest "deltas vs previous".
CREATE TABLE IF NOT EXISTS watch_runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at   TEXT,
    n_candidates  INTEGER NOT NULL DEFAULT 0,
    n_new         INTEGER NOT NULL DEFAULT 0,
    n_extracted   INTEGER NOT NULL DEFAULT 0,
    dry_run       INTEGER NOT NULL DEFAULT 0,
    digest_path   TEXT,
    notes         TEXT
);

-- Resumable corpus-build cursor. The unit of work is one
-- (seed, kind, jurisdiction, date-window) cell. A cell crawled once is
-- marked 'done' and never re-crawled — this is the "don't scan from the
-- beginning every time" guarantee. Refresh just appends new windows.
CREATE TABLE IF NOT EXISTS crawl_cursor (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    seed          TEXT NOT NULL,        -- watchlist entry text
    seed_kind     TEXT NOT NULL,        -- competitor|target|chemotype
    jurisdiction  TEXT NOT NULL,        -- US|EP|CN|WO
    window_start  TEXT NOT NULL,        -- 'YYYY-MM-DD' priority, inclusive
    window_end    TEXT NOT NULL,        -- 'YYYY-MM-DD' priority, exclusive
    status        TEXT NOT NULL DEFAULT 'pending', -- pending|done|failed
    n_found       INTEGER NOT NULL DEFAULT 0,
    last_run_id   INTEGER,
    updated_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(seed, seed_kind, jurisdiction, window_start, window_end)
);

CREATE INDEX IF NOT EXISTS idx_cursor_status ON crawl_cursor(status);
CREATE INDEX IF NOT EXISTS idx_cursor_seed
    ON crawl_cursor(seed, seed_kind, jurisdiction);

-- Patent-family graph (US/EP/CN/WO siblings of one invention), scraped
-- from each Google Patents page's "Also published as" block.
CREATE TABLE IF NOT EXISTS patent_family (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    family_key          TEXT NOT NULL,  -- scraped family id or representative pub
    publication_number  TEXT NOT NULL UNIQUE,
    country             TEXT,
    relation            TEXT,           -- 'self'|'also_published_as'
    discovered_via      TEXT,           -- pub whose page revealed this member
    created_at          TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_family_key ON patent_family(family_key);
