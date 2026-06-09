"""Per-paper extraction pipeline.

    load_paper
        │
        ├── MolAgent  ─┐
        ├── BioAgent  ─┼─▶ SARAgent ─▶ ReviewerAgent ─▶ SQLite write
        └── SynAgent  ─┘

MolAgent/BioAgent/SynAgent run in parallel via ThreadPoolExecutor (we
benchmarked 2.61x speedup at N=3 earlier — see EXPLORATION.md §
"Parallelism benchmark"). SARAgent and ReviewerAgent are sequential
because they depend on the three upstream outputs.
"""
from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from .agents.base import (
    BioAgentOutput,
    MolAgentOutput,
    ProtacAgentOutput,
    ReviewFlag,
    ReviewerOutput,
    SARAgentOutput,
    SynAgentOutput,
    TargetAgentOutput,
)
from .agents.bio_agent import run_bio_agent
from .agents.mol_agent import run_mol_agent
from .agents.protac_agent import run_protac_agent
from .agents.reaction_processor import join_reactions
from .agents.reviewer_agent import run_reviewer_agent
from .agents.sar_agent import run_sar_agent
from .agents.syn_agent import run_syn_agent
from .agents.target_agent import run_target_agent
from .loader import Paper, load_paper
from .store import sqlite_store as store
from .vision import table_detector

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    paper_id: int
    filename: str
    mol: MolAgentOutput
    bio: BioAgentOutput
    syn: SynAgentOutput
    sar: SARAgentOutput
    review: ReviewerOutput
    target: TargetAgentOutput = field(default_factory=TargetAgentOutput)
    protac: ProtacAgentOutput = field(default_factory=ProtacAgentOutput)
    errors: list[str] = field(default_factory=list)


def _save_result_json(result: "ExtractionResult", result_dir: Path) -> Path:
    """Persist extraction result as JSON for permanent caching."""
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / f"{Path(result.filename).stem}.json"
    data = dataclasses.asdict(result)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))
    logger.info("saved result JSON: %s", path.name)
    return path


def load_result_json(path: Path) -> dict | None:
    """Load a previously cached extraction result dict, or None on miss."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        logger.warning("failed to load result cache: %s", path)
        return None


def _run_upstream_parallel(paper: Paper) -> tuple[MolAgentOutput, BioAgentOutput, SynAgentOutput, TargetAgentOutput, list[str]]:
    """Run Mol/Bio/Syn/Target in parallel. Returns outputs + list of error strings."""
    errors: list[str] = []
    # Warm TATR under the GIL BEFORE opening the pool — MolAgent and
    # BioAgent both call into table_detector, and the lazy `from
    # transformers import ...` inside _detector/_structurer will race
    # otherwise (one thread sees a half-initialized transformers module
    # and raises ImportError).
    try:
        table_detector.warmup()
    except Exception as e:
        logger.exception("TATR warmup failed")
        errors.append(f"TATR warmup: {e}")
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        fut_mol = ex.submit(run_mol_agent, paper)
        fut_bio = ex.submit(run_bio_agent, paper)
        fut_syn = ex.submit(run_syn_agent, paper)
        fut_tgt = ex.submit(run_target_agent, paper)

        def _get(fut, name, empty_cls):
            try:
                return fut.result()
            except Exception as e:
                logger.exception("%s failed on %s", name, paper.filename)
                errors.append(f"{name}: {e}")
                return empty_cls()

        mol = _get(fut_mol, "MolAgent", MolAgentOutput)
        bio = _get(fut_bio, "BioAgent", BioAgentOutput)
        syn = _get(fut_syn, "SynAgent", SynAgentOutput)
        tgt = _get(fut_tgt, "TargetAgent", TargetAgentOutput)
    return mol, bio, syn, tgt, errors


def _persist(
    db_path: Path,
    filename: str,
    n_pages: int,
    mol: MolAgentOutput,
    bio: BioAgentOutput,
    syn: SynAgentOutput,
    sar: SARAgentOutput,
    review: ReviewerOutput,
    target: TargetAgentOutput,
    protac: ProtacAgentOutput,
    status: str,
) -> int:
    """Write everything into SQLite in one transaction. Returns paper_id."""
    with store.connect(db_path) as con:
        paper_id = store.upsert_paper(con, filename, n_pages=n_pages)

        # scaffolds → id map keyed by source
        scaffold_fk_by_source: dict[str, int] = {}
        for sc in mol.scaffolds:
            sid = store.insert_scaffold(
                con, paper_id, sc.source,
                scaffold_name=sc.scaffold_name,
                scaffold_smiles=sc.scaffold_smiles,
                r_group_labels=sc.r_group_labels,
                page_num=sc.page_num,
            )
            scaffold_fk_by_source[sc.source] = sid

        # compounds
        compound_fk_by_cid: dict[str, int] = {}
        for cmpd in mol.compounds:
            scaffold_fk = scaffold_fk_by_source.get(cmpd.scaffold_source or "")
            cid = store.insert_compound(
                con, paper_id, cmpd.compound_id,
                label_raw=cmpd.label_raw,
                canonical_smiles=cmpd.canonical_smiles,
                scaffold_id=scaffold_fk,
                r_groups=cmpd.r_groups,
                page_num=cmpd.page_num,
                notes=cmpd.notes,
            )
            compound_fk_by_cid[cmpd.compound_id] = cid

        # assays — link compound_fk where possible
        for a in bio.assays:
            store.insert_assay(
                con, paper_id, a.compound_id,
                compound_fk=compound_fk_by_cid.get(a.compound_id),
                assay_name=a.assay_name,
                target=a.target,
                readout_type=a.readout_type,
                value=a.value,
                unit=a.unit,
                concentration=a.concentration,
                conditions=a.conditions,
                assay_type=a.assay_type,
                cell_line=a.cell_line,
                assay_format=a.assay_format,
                page_num=a.page_num,
                notes=a.notes,
            )

        # reactions
        for r in syn.reactions:
            store.insert_reaction(
                con, paper_id, r.level,
                scheme=r.scheme,
                step_label=r.step_label,
                reactant_smiles=r.reactant_smiles,
                product_smiles=r.product_smiles,
                reagents=r.reagents,
                solvent=r.solvent,
                temperature=r.temperature,
                time_text=r.time_text,
                yield_percent=r.yield_percent,
                page_num=r.page_num,
                notes=r.notes,
            )

        # joined reactions (training-ready)
        joined = join_reactions(syn)
        for jr in joined:
            store.insert_joined_reaction(
                con, paper_id,
                scheme=jr.scheme,
                step_label=jr.step_label,
                reactant_smiles=jr.reactant_smiles,
                product_smiles=jr.product_smiles,
                reaction_smiles=jr.reaction_smiles,
                reaction_class=jr.reaction_class,
                reagents=jr.reagents,
                reagent_smiles=jr.reagent_smiles,
                catalyst=jr.catalyst,
                solvent=jr.solvent,
                temperature=jr.temperature,
                time_text=jr.time_text,
                yield_percent=jr.yield_percent,
                page_num=jr.page_num,
            )

        # adme properties
        for ad in bio.adme:
            store.insert_adme_property(
                con, paper_id, ad.compound_id, ad.property_name,
                compound_fk=compound_fk_by_cid.get(ad.compound_id),
                value=ad.value,
                unit=ad.unit,
                species_or_system=ad.species_or_system,
                route=ad.route,
                dose=ad.dose,
                conditions=ad.conditions,
                page_num=ad.page_num,
                notes=ad.notes,
            )

        # sar notes
        for sn in sar.sar_notes:
            store.insert_sar_note(
                con, paper_id, sn.change_description, sn.target_context,
                from_compound_id=sn.from_compound_id,
                to_compound_id=sn.to_compound_id,
                effect=sn.effect,
                rationale=sn.rationale,
                evidence_page=sn.evidence_page,
            )

        # review flags — reviewer agent's own flags plus scaffold-audit
        # flags emitted by MolAgent. For mol.flags with table_name=
        # 'scaffolds' we fill row_id from the per-source FK map so the
        # flag links to the right scaffold row in the DB.
        all_flags = list(review.flags)
        for mf in mol.flags:
            row_id = mf.row_id
            if mf.table_name == "scaffolds" and row_id is None:
                # Try to recover the scaffold source from the description
                # (it is formatted as "Scaffold audit flagged <source> on ...")
                import re as _re
                match = _re.search(r"flagged (\S+) on", mf.description)
                if match:
                    row_id = scaffold_fk_by_source.get(match.group(1))
            all_flags.append(ReviewFlag(
                table_name=mf.table_name, row_id=row_id,
                severity=mf.severity, flag_type=mf.flag_type,
                description=mf.description, suggested_fix=mf.suggested_fix,
            ))
        for f in all_flags:
            store.insert_review_flag(
                con, paper_id, f.table_name, f.severity, f.flag_type, f.description,
                row_id=f.row_id,
                suggested_fix=f.suggested_fix,
            )

        # targets
        for t in target.targets:
            store.insert_target(
                con, paper_id, t.gene_name,
                organism=t.organism,
                uniprot_id=t.uniprot_id,
                pdb_id=t.pdb_id,
                pdb_is_new=t.pdb_is_new,
                protein_name=t.protein_name,
                isoform_or_mutant=t.isoform_or_mutant,
                sequence_source=t.sequence_source,
                construct_range=t.construct_range,
                notes=t.notes,
                page_num=t.page_num,
            )

        # protac components
        for pc in protac.components:
            store.insert_protac_component(
                con, paper_id, pc.compound_id,
                compound_fk=compound_fk_by_cid.get(pc.compound_id),
                full_smiles=pc.full_smiles,
                warhead_smiles=pc.warhead_smiles,
                linker_smiles=pc.linker_smiles,
                e3_ligand_smiles=pc.e3_ligand_smiles,
                e3_ligase=pc.e3_ligase,
                target=pc.target,
                linker_type=pc.linker_type,
                linker_length=pc.linker_length,
                exit_vector_warhead=pc.exit_vector_warhead,
                exit_vector_e3=pc.exit_vector_e3,
                dc50_nm=pc.dc50_nm,
                dmax_pct=pc.dmax_pct,
                page_num=pc.page_num,
                notes=pc.notes,
            )

        store.set_paper_status(con, paper_id, status)
        return paper_id


def extract_paper(
    pdf_path: Path,
    *,
    db_path: Path,
    work_dir: Path,
    result_dir: Path | None = None,
) -> ExtractionResult:
    """End-to-end extraction of a single paper."""
    # Idempotent schema init — safe on a fresh or existing DB because
    # schema.sql uses CREATE TABLE IF NOT EXISTS throughout.
    store.init_db(db_path)

    paper = load_paper(pdf_path, work_dir=work_dir / Path(pdf_path).stem)
    logger.info("loaded %s (%d pages)", paper.filename, paper.n_pages)

    try:
        mol, bio, syn, tgt, errors = _run_upstream_parallel(paper)

        try:
            sar = run_sar_agent(paper, mol, bio, syn)
        except Exception as e:
            logger.exception("SARAgent failed")
            errors.append(f"SARAgent: {e}")
            sar = SARAgentOutput()

        try:
            review = run_reviewer_agent(paper, mol, bio, syn, sar)
        except Exception as e:
            logger.exception("ReviewerAgent failed")
            errors.append(f"ReviewerAgent: {e}")
            review = ReviewerOutput()

        try:
            protac = run_protac_agent(paper, mol, bio)
        except Exception as e:
            logger.exception("ProtacAgent failed")
            errors.append(f"ProtacAgent: {e}")
            protac = ProtacAgentOutput()

        status = "reviewed" if not errors else "extracted"
        paper_id = _persist(
            db_path, paper.filename, paper.n_pages,
            mol, bio, syn, sar, review, tgt, protac, status,
        )
        result = ExtractionResult(
            paper_id=paper_id,
            filename=paper.filename,
            mol=mol, bio=bio, syn=syn, sar=sar, review=review,
            target=tgt, protac=protac,
            errors=errors,
        )
        if result_dir is not None:
            _save_result_json(result, result_dir)
        return result
    finally:
        paper.close()
