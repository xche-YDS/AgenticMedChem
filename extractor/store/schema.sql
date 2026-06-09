-- MedChem extractor SQLite schema.
-- Each paper gets one papers row; compounds/assays/reactions/sar_notes
-- link back via paper_id. review_flags is Reviewer output.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS papers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    filename    TEXT NOT NULL UNIQUE,
    title       TEXT,
    doi         TEXT,
    year        INTEGER,
    journal     TEXT,
    n_pages     INTEGER,
    status      TEXT NOT NULL DEFAULT 'pending',  -- pending|extracted|reviewed|failed
    created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS scaffolds (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id         INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    source           TEXT NOT NULL,                -- 't1','t2','fig3','sch2'
    scaffold_name    TEXT,                         -- 'pyrido[3,2-d]pyrimidine'
    scaffold_smiles  TEXT,                         -- with [*:1],[*:2] attachment points
    r_group_labels   TEXT,                         -- JSON list: ['R1','R2']
    page_num         INTEGER,
    created_at       TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(paper_id, source)
);

CREATE TABLE IF NOT EXISTS compounds (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id          INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    compound_id       TEXT NOT NULL,               -- 't1-2a','fig5-1','sch2-13'
    label_raw         TEXT,                        -- '2a' (as printed)
    canonical_smiles  TEXT,                        -- dedupe key within paper
    scaffold_id       INTEGER REFERENCES scaffolds(id) ON DELETE SET NULL,
    r_groups_json     TEXT,                        -- {'R1':'OC(C)C','R2':'c1ccncc1'}
    source            TEXT,                        -- where observed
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
    compound_id   TEXT NOT NULL,                   -- denormalized for joins pre-FK fill
    assay_name    TEXT,                            -- 'Mnk1 inhibition', 'cell proliferation'
    target        TEXT,                            -- 'Mnk1','PIM1','MV4-11'
    readout_type  TEXT,                            -- 'IC50','%inhibition','EC50','Ki'
    value         REAL,
    unit          TEXT,                            -- 'nM','µM','%'
    concentration TEXT,                            -- '100 nM'
    conditions    TEXT,                            -- inequality flag, SD, footnote ref
    assay_type    TEXT,                            -- 'enzymatic','cell-based','binding','functional'
    cell_line     TEXT,                            -- 'MOLM-13','MV4-11','HEK293T'
    assay_format  TEXT,                            -- 'HTRF','AlphaScreen','MTT','CellTiter-Glo'
    page_num      INTEGER,
    notes         TEXT
);

CREATE INDEX IF NOT EXISTS idx_assays_paper ON assays(paper_id);
CREATE INDEX IF NOT EXISTS idx_assays_cid ON assays(paper_id, compound_id);

CREATE TABLE IF NOT EXISTS reactions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id         INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    scheme           TEXT,                         -- 'sch1','sch2'
    step_label       TEXT,                         -- 'a','b','c' (scheme footnote keys)
    level            INTEGER NOT NULL,             -- 1=route overview, 2=per-step detail
    reactant_smiles  TEXT,                         -- '.'-joined if multiple
    product_smiles   TEXT,
    reagents         TEXT,                         -- 'Ph3P, DIAD'
    solvent          TEXT,                         -- 'dry THF'
    temperature      TEXT,                         -- 'r.t.', '80 °C'
    time_text        TEXT,                         -- '4 h', 'overnight'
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
    reaction_smiles  TEXT,                         -- 'reactants>reagents>product' USPTO format
    reaction_class   TEXT,                         -- 'Suzuki','SNAr','amide_coupling'
    reagents         TEXT,                         -- original text
    reagent_smiles   TEXT,                         -- dot-separated SMILES of reagents
    catalyst         TEXT,                         -- 'Pd(dppf)Cl2'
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
    compound_id       TEXT NOT NULL,                   -- denormalized raw label
    property_name     TEXT NOT NULL,                   -- 'HLM CLint','Caco-2 Papp A→B','PPB',...
    value             REAL,
    unit              TEXT,                            -- 'min','nm/s','%','μM','mL/min/kg',...
    species_or_system TEXT,                            -- 'human','rat','HLM','Caco-2',...
    route             TEXT,                            -- 'po','iv' (in-vivo PK)
    dose              TEXT,                            -- '10 mg/kg'
    conditions        TEXT,                            -- inequality, SD, footnote
    page_num          INTEGER,
    notes             TEXT
);

CREATE INDEX IF NOT EXISTS idx_adme_paper ON adme_properties(paper_id);
CREATE INDEX IF NOT EXISTS idx_adme_cid ON adme_properties(paper_id, compound_id);

CREATE TABLE IF NOT EXISTS sar_notes (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id           INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    from_compound_id   TEXT,                       -- 't1-2a'
    to_compound_id     TEXT,                       -- 't1-2h'
    change_description TEXT NOT NULL,              -- 'isopropoxy → cyclohexylmethoxy'
    effect             TEXT,                       -- 'Mnk1 IC50 230→45 nM'
    target_context     TEXT NOT NULL,              -- 'true'|'false'|'mixed'
    rationale          TEXT,                       -- paper's stated reason
    evidence_page      INTEGER,
    notes              TEXT
);

CREATE INDEX IF NOT EXISTS idx_sar_paper ON sar_notes(paper_id);

CREATE TABLE IF NOT EXISTS protac_components (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id            INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    compound_fk         INTEGER REFERENCES compounds(id) ON DELETE CASCADE,
    compound_id         TEXT NOT NULL,                -- raw label
    full_smiles         TEXT,                         -- complete PROTAC molecule
    warhead_smiles      TEXT,                         -- target-binding ligand with [*:1] attachment
    linker_smiles       TEXT,                         -- linker with [*:1] and [*:2] attachment points
    e3_ligand_smiles    TEXT,                         -- E3 ligase ligand with [*:2] attachment
    e3_ligase           TEXT,                         -- 'CRBN','VHL','IAP','MDM2','DCAF15','DCAF16'
    target              TEXT,                         -- target protein gene name
    linker_type         TEXT,                         -- 'alkyl','PEG','piperazine','click','mixed'
    linker_length       INTEGER,                      -- number of heavy atoms in linker
    exit_vector_warhead TEXT,                         -- attachment chemistry on warhead side
    exit_vector_e3      TEXT,                         -- attachment chemistry on E3 side
    dc50_nm             REAL,                         -- DC50 in nM if available
    dmax_pct            REAL,                         -- Dmax in % if available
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
    gene_name          TEXT NOT NULL,                -- 'FGFR2','NUAK1','JAK1'
    organism           TEXT,                         -- 'Homo sapiens','Mus musculus'
    uniprot_id         TEXT,                         -- 'Q9H0K1' (best guess if no PDB)
    pdb_id             TEXT,                         -- '8XYZ' (newly deposited only)
    pdb_is_new         INTEGER NOT NULL DEFAULT 0,   -- 1 = deposited by this paper, 0 = cited
    protein_name       TEXT,                         -- 'NUAK family kinase 1'
    isoform_or_mutant  TEXT,                         -- 'V565F','wild-type','isoform 2'
    sequence_source    TEXT,                         -- 'pdb','uniprot','inferred'
    construct_range    TEXT,                         -- '1-300','kinase domain 50-350'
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
    table_name    TEXT NOT NULL,                   -- 'compounds','assays',etc
    row_id        INTEGER,                         -- FK into that table, nullable
    severity      TEXT NOT NULL,                   -- 'low'|'medium'|'high'
    flag_type     TEXT NOT NULL,                   -- 'missing'|'mismatch'|'hallucination'
    description   TEXT NOT NULL,
    suggested_fix TEXT,
    resolved      INTEGER NOT NULL DEFAULT 0,      -- 0/1 bool
    created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_flags_paper ON review_flags(paper_id);
