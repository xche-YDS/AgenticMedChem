"""Shared dataclasses used by multiple agents."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

TargetContext = Literal["true", "false", "mixed"]
Confidence = Literal["low", "medium", "high"]


@dataclass
class ScaffoldRecord:
    source: str                        # 't1','t2','fig5','sch2'
    scaffold_name: str | None          # 'pyrido[3,2-d]pyrimidine'
    scaffold_smiles: str | None        # with [*:1],[*:2] attachment points
    r_group_labels: list[str]          # ['R1','R2']
    page_num: int | None


@dataclass
class CompoundRecord:
    compound_id: str                   # 't1-2a' etc
    label_raw: str                     # '2a' as printed
    scaffold_source: str | None        # matches ScaffoldRecord.source
    r_groups: dict[str, str]           # {'R1':'OC(C)C','R2':'c1cncn1'}
    canonical_smiles: str | None       # assembled via RDKit
    page_num: int | None
    notes: str | None = None


@dataclass
class AssayRecord:
    compound_id: str
    assay_name: str | None
    target: str | None
    readout_type: str | None           # 'IC50','EC50','%inhibition','Ki'
    value: float | None
    unit: str | None
    concentration: str | None          # test concentration e.g. '100 nM'
    conditions: str | None
    assay_type: str | None = None      # 'enzymatic','cell-based','binding','functional'
    cell_line: str | None = None       # 'MOLM-13','MV4-11','HEK293T'
    assay_format: str | None = None    # 'HTRF','AlphaScreen','MTT','CellTiter-Glo'
    page_num: int | None = None
    notes: str | None = None


@dataclass
class ReactionRecord:
    level: int                         # 1 or 2
    scheme: str | None
    step_label: str | None             # 'a','b'
    reactant_smiles: str | None
    product_smiles: str | None
    reagents: str | None
    solvent: str | None
    temperature: str | None
    time_text: str | None
    yield_percent: float | None
    page_num: int | None
    notes: str | None = None


@dataclass
class JoinedReaction:
    """Level 1 + Level 2 merged, with training-ready fields."""
    scheme: str | None
    step_label: str | None
    # From Level 1
    reactant_smiles: str | None
    product_smiles: str | None
    # From Level 2
    reagents: str | None
    solvent: str | None
    temperature: str | None
    time_text: str | None
    yield_percent: float | None
    page_num: int | None
    # Derived / enriched
    reaction_smiles: str | None = None   # "reactants>>product" USPTO-style
    reaction_class: str | None = None    # "Suzuki", "SNAr", "amide_coupling"
    reagent_smiles: str | None = None    # parseable reagents as dot-separated SMILES
    catalyst: str | None = None          # catalyst extracted from reagent text


@dataclass
class ADMERecord:
    compound_id: str                   # raw label as printed
    property_name: str                 # 'microsomal stability','Caco-2 Papp A→B','PPB','hERG IC50',...
    value: float | None
    unit: str | None                   # 'min','nm/s','%','μM','mL/min/kg','ng/mL','h',...
    species_or_system: str | None      # 'human','rat','mouse','HLM','RLM','MLM','Caco-2'
    route: str | None                  # 'po','iv' (in-vivo PK)
    dose: str | None                   # '10 mg/kg' (in-vivo PK)
    conditions: str | None             # qualifiers, inequalities, footnotes
    page_num: int | None = None
    notes: str | None = None


@dataclass
class SARNoteRecord:
    from_compound_id: str | None
    to_compound_id: str | None
    change_description: str
    effect: str | None
    target_context: TargetContext
    rationale: str | None
    evidence_page: int | None


@dataclass
class ReviewFlag:
    table_name: str                    # which table this flag targets
    row_id: int | None                 # FK into that table, if known
    severity: Literal["low", "medium", "high"]
    flag_type: str                     # 'missing','mismatch','hallucination'
    description: str
    suggested_fix: str | None = None


@dataclass
class ProtacComponentRecord:
    compound_id: str                   # raw label
    full_smiles: str | None            # complete PROTAC
    warhead_smiles: str | None         # with [*:1] attachment point
    linker_smiles: str | None          # with [*:1] and [*:2] attachment points
    e3_ligand_smiles: str | None       # with [*:2] attachment point
    e3_ligase: str | None              # 'CRBN','VHL','IAP','MDM2'
    target: str | None                 # target protein gene name
    linker_type: str | None            # 'alkyl','PEG','piperazine','click','mixed'
    linker_length: int | None          # heavy atoms in linker
    exit_vector_warhead: str | None    # attachment chemistry warhead side
    exit_vector_e3: str | None         # attachment chemistry E3 side
    dc50_nm: float | None = None
    dmax_pct: float | None = None
    page_num: int | None = None
    notes: str | None = None


@dataclass
class ProtacAgentOutput:
    components: list[ProtacComponentRecord] = field(default_factory=list)


@dataclass
class GlueComponentRecord:
    compound_id: str
    full_smiles: str | None
    e3_ligase: str | None              # 'CRBN','DCAF15','DCAF16','KEAP1','RNF114'
    e3_binding_motif_smiles: str | None  # substructure binding the E3
    neo_substrate: str | None          # 'IKZF1','GSPT1','CK1A','SALL4','BRD9',...
    binary_kd_e3_nm: float | None = None
    ternary_kd_nm: float | None = None
    dc50_nm: float | None = None
    dmax_pct: float | None = None
    page_num: int | None = None
    notes: str | None = None


@dataclass
class GlueAgentOutput:
    components: list[GlueComponentRecord] = field(default_factory=list)


@dataclass
class MarkushGenusRecord:
    claim_number: str | None
    scaffold_smiles: str | None
    r_groups: list[dict]                # [{label, definition_text, raw_text}]
    source_page: int | None
    notes: str | None = None


@dataclass
class MarkushGenusOutput:
    definitions: list[MarkushGenusRecord] = field(default_factory=list)


@dataclass
class TargetRecord:
    gene_name: str                     # 'FGFR2','NUAK1','JAK1'
    organism: str | None               # 'Homo sapiens'
    uniprot_id: str | None             # 'Q9H0K1'
    pdb_id: str | None                 # '8XYZ'
    pdb_is_new: bool                   # True if deposited by this paper
    protein_name: str | None           # 'NUAK family kinase 1'
    isoform_or_mutant: str | None      # 'V565F','wild-type'
    sequence_source: str | None        # 'pdb','uniprot','inferred'
    construct_range: str | None        # 'kinase domain 50-350'
    notes: str | None = None
    page_num: int | None = None


@dataclass
class TargetAgentOutput:
    targets: list[TargetRecord] = field(default_factory=list)


@dataclass
class MolAgentOutput:
    scaffolds: list[ScaffoldRecord] = field(default_factory=list)
    compounds: list[CompoundRecord] = field(default_factory=list)
    # Scaffold-audit flags emitted by verify_scaffold() during extraction.
    # Persisted to review_flags with table_name='scaffolds'.
    flags: list[ReviewFlag] = field(default_factory=list)


@dataclass
class BioAgentOutput:
    assays: list[AssayRecord] = field(default_factory=list)
    adme: list[ADMERecord] = field(default_factory=list)


@dataclass
class SynAgentOutput:
    reactions: list[ReactionRecord] = field(default_factory=list)


@dataclass
class SARAgentOutput:
    sar_notes: list[SARNoteRecord] = field(default_factory=list)


@dataclass
class ReviewerOutput:
    flags: list[ReviewFlag] = field(default_factory=list)
