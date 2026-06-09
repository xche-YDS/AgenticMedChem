"""Per-patent extraction pipeline.

Mirrors `extractor.pipeline.extract_paper` but:
  - Loads via `patents.loader.load_patent` so we get a section index.
  - Runs MarkushGenusAgent on CLAIMS pages alongside Mol/Bio/Target.
  - Runs the new MolecularGlueAgent in place of ProtacAgent for TPD glues.
  - Persists into the patents.db (patents_schema.sql) via patents_store.

Result JSON is cached per patent under work_dir/{stem}/result.json so
re-runs skip LLM calls.
"""
from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from ..agents.base import (
    BioAgentOutput,
    GlueAgentOutput,
    MarkushGenusOutput,
    MolAgentOutput,
    ReviewFlag,
    ReviewerOutput,
    SARAgentOutput,
    SynAgentOutput,
    TargetAgentOutput,
)
from ..agents.bio_agent import run_bio_agent
from ..agents.glue_agent import run_glue_agent
from ..agents.markush_genus_agent import run_markush_genus_agent
from ..agents.mol_agent import run_mol_agent
from ..agents.reviewer_agent import run_reviewer_agent
from ..agents.sar_agent import run_sar_agent
from ..agents.target_agent import run_target_agent
from ..store import patents_store as store
from ..vision import table_detector
from .fetcher import (
    fetch_biblio_summary_auto,
    fetch_patent_pdf,
    parse_number,
)
from .loader import PatentPaper, load_patent

logger = logging.getLogger(__name__)


@dataclass
class PatentExtractionResult:
    paper_id: int
    filename: str
    publication_number: str | None
    mol: MolAgentOutput
    bio: BioAgentOutput
    target: TargetAgentOutput
    genus: MarkushGenusOutput
    glue: GlueAgentOutput
    review: ReviewerOutput
    biblio: dict = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _save_result_json(result: PatentExtractionResult, result_dir: Path) -> Path:
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / f"{Path(result.filename).stem}.json"
    data = dataclasses.asdict(result)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))
    logger.info("saved patent result JSON: %s", path.name)
    return path


def load_result_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        logger.warning("failed to load patent result cache: %s", path)
        return None


def _run_upstream_parallel(
    pp: PatentPaper,
) -> tuple[MolAgentOutput, BioAgentOutput, TargetAgentOutput, MarkushGenusOutput, list[str]]:
    """Run Mol/Bio/Target/MarkushGenus in parallel."""
    errors: list[str] = []
    try:
        table_detector.warmup()
    except Exception as e:
        logger.exception("TATR warmup failed")
        errors.append(f"TATR warmup: {e}")

    # Patent multi-page Markush table extraction — DEFAULT ON. The
    # scaffold is read once per table; continuation pages are
    # Pass-2-only (OCSR-first), so the old 240 s scaffold-vision
    # timeout-per-page is gone. Disable with EXTRACTOR_PATENT_TABLES=0.
    if os.environ.get("EXTRACTOR_PATENT_TABLES", "1") != "0":
        table_groups = pp.sections.contiguous_table_groups() or None
    else:
        table_groups = None
    def _get(fut, name, empty_cls):
        try:
            return fut.result()
        except Exception as e:
            logger.exception("%s failed on %s", name, pp.filename)
            errors.append(f"{name}: {e}")
            return empty_cls()

    # MarkushGenusAgent runs FIRST (one fast vision call) so MolAgent can
    # reuse its Markush core (with [*:N]) as the table scaffold — OCR/OCSR
    # cannot produce a Markush core. genus failure → empty → MolAgent
    # falls back to the scaffold-crop-read path.
    try:
        genus = run_markush_genus_agent(pp)
    except Exception as e:
        logger.exception("MarkushGenusAgent failed on %s", pp.filename)
        errors.append(f"MarkushGenusAgent: {e}")
        genus = MarkushGenusOutput()

    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        fut_mol = ex.submit(
            run_mol_agent, pp.paper,
            table_groups=table_groups, genus=genus,
        )
        fut_bio = ex.submit(run_bio_agent, pp.paper)
        fut_tgt = ex.submit(run_target_agent, pp.paper)
        mol = _get(fut_mol, "MolAgent", MolAgentOutput)
        bio = _get(fut_bio, "BioAgent", BioAgentOutput)
        tgt = _get(fut_tgt, "TargetAgent", TargetAgentOutput)
    return mol, bio, tgt, genus, errors


def _persist(
    db_path: Path,
    *,
    filename: str,
    n_pages: int,
    biblio: dict,
    mol: MolAgentOutput,
    bio: BioAgentOutput,
    target: TargetAgentOutput,
    genus: MarkushGenusOutput,
    glue: GlueAgentOutput,
    review: ReviewerOutput,
    status: str,
) -> int:
    """Write everything to patents.db in one transaction. Returns paper_id."""
    with store.connect(db_path) as con:
        paper_id = store.upsert_patent(
            con, filename,
            publication_number=biblio.get("publication_number"),
            kind_code=biblio.get("kind_code"),
            publication_date=biblio.get("publication_date"),
            priority_date=biblio.get("priority_date"),
            assignee=biblio.get("assignee"),
            family_id=biblio.get("family_id"),
            inventor_names=biblio.get("inventor_names"),
            cpc_codes=biblio.get("cpc_codes"),
            title=biblio.get("title"),
            n_pages=n_pages,
        )

        # scaffolds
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

        # markush_definitions (genus capture)
        for g in genus.definitions:
            store.insert_markush_definition(
                con, paper_id,
                claim_number=g.claim_number,
                scaffold_smiles=g.scaffold_smiles,
                r_groups=g.r_groups,
                source_page=g.source_page,
                notes=g.notes,
            )

        # compounds — batch insert for the patent case
        compound_rows = []
        for cmpd in mol.compounds:
            scaffold_fk = scaffold_fk_by_source.get(cmpd.scaffold_source or "")
            compound_rows.append({
                "compound_id": cmpd.compound_id,
                "label_raw": cmpd.label_raw,
                "canonical_smiles": cmpd.canonical_smiles,
                "scaffold_id": scaffold_fk,
                "r_groups": cmpd.r_groups,
                "page_num": cmpd.page_num,
                "notes": cmpd.notes,
            })
        store.insert_compounds_bulk(con, paper_id, compound_rows)

        # Re-fetch compound FKs (bulk insert doesn't yield them per row)
        compound_fk_by_cid: dict[str, int] = {
            r["compound_id"]: r["id"]
            for r in store.fetch_compounds(con, paper_id)
        }

        # assays — batch insert with compound_fk resolution
        assay_rows = []
        for a in bio.assays:
            assay_rows.append({
                "compound_id": a.compound_id,
                "compound_fk": compound_fk_by_cid.get(a.compound_id),
                "assay_name": a.assay_name,
                "target": a.target,
                "readout_type": a.readout_type,
                "value": a.value,
                "unit": a.unit,
                "concentration": a.concentration,
                "conditions": a.conditions,
                "assay_type": a.assay_type,
                "cell_line": a.cell_line,
                "assay_format": a.assay_format,
                "page_num": a.page_num,
                "notes": a.notes,
            })
        store.insert_assays_bulk(con, paper_id, assay_rows)

        # adme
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

        # glue components
        for gc in glue.components:
            store.insert_glue_component(
                con, paper_id, gc.compound_id,
                compound_fk=compound_fk_by_cid.get(gc.compound_id),
                full_smiles=gc.full_smiles,
                e3_ligase=gc.e3_ligase,
                e3_binding_motif_smiles=gc.e3_binding_motif_smiles,
                neo_substrate=gc.neo_substrate,
                binary_kd_e3_nm=gc.binary_kd_e3_nm,
                ternary_kd_nm=gc.ternary_kd_nm,
                dc50_nm=gc.dc50_nm,
                dmax_pct=gc.dmax_pct,
                page_num=gc.page_num,
                notes=gc.notes,
            )

        # review flags from MolAgent scaffold audits + ReviewerAgent flags
        all_flags = list(review.flags)
        for mf in mol.flags:
            row_id = mf.row_id
            if mf.table_name == "scaffolds" and row_id is None:
                import re as _re
                m = _re.search(r"flagged (\S+) on", mf.description)
                if m:
                    row_id = scaffold_fk_by_source.get(m.group(1))
            all_flags.append(ReviewFlag(
                table_name=mf.table_name, row_id=row_id,
                severity=mf.severity, flag_type=mf.flag_type,
                description=mf.description, suggested_fix=mf.suggested_fix,
            ))
        for f in all_flags:
            store.insert_review_flag(
                con, paper_id, f.table_name, f.severity, f.flag_type, f.description,
                row_id=f.row_id, suggested_fix=f.suggested_fix,
            )

        store.set_paper_status(con, paper_id, status)
        return paper_id


def extract_patent(
    *,
    pdf_path: Path | None = None,
    publication_number: str | None = None,
    db_path: Path,
    work_dir: Path,
    result_dir: Path | None = None,
    fetch_biblio_meta: bool = True,
) -> PatentExtractionResult:
    """End-to-end extraction of a single patent.

    Provide either `pdf_path` (local) or `publication_number` (fetched from
    EPO OPS). When `publication_number` is given without a local pdf, the
    PDF is fetched and cached.
    """
    store.init_patents_db(db_path)

    # ---- Acquire the PDF ----
    pn_obj = None
    if pdf_path is None:
        if not publication_number:
            raise ValueError("provide pdf_path or publication_number")
        pn_obj = parse_number(publication_number)
        pdf_path = fetch_patent_pdf(publication_number)
    else:
        pdf_path = Path(pdf_path)
        if publication_number:
            pn_obj = parse_number(publication_number)

    pdf_path = pdf_path.resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    # ---- Biblio (best effort) ----
    biblio: dict = {}
    if fetch_biblio_meta and (publication_number or pn_obj):
        try:
            biblio = fetch_biblio_summary_auto(
                publication_number or pn_obj.full
            )
        except Exception as e:
            logger.warning("biblio fetch failed for %s: %s", publication_number, e)

    # ---- Load + section index ----
    # Chinese (CNIPA) patents need Simplified-Chinese OCR. Detect from the
    # publication number country; everything else stays English-only.
    ocr_lang = None
    if pn_obj is not None and pn_obj.country == "CN":
        ocr_lang = "chi_sim+eng"
        logger.info("CN patent — using OCR lang %s", ocr_lang)
    pp = load_patent(
        pdf_path, work_dir=work_dir / pdf_path.stem, ocr_lang=ocr_lang
    )
    logger.info(
        "loaded patent %s (%d pages); sections=%s",
        pp.filename, pp.n_pages,
        {k: f"p{v[0]}-{v[1]}" for k, v in pp.sections.sections.items()},
    )

    try:
        mol, bio, tgt, genus, errors = _run_upstream_parallel(pp)

        # SAR notes are nice-to-have on patents; many lack the cross-row
        # narrative that papers have. Skip on failure rather than aborting.
        try:
            sar = run_sar_agent(pp.paper, mol, bio, SynAgentOutput())
        except Exception as e:
            logger.warning("SARAgent failed (non-fatal): %s", e)
            errors.append(f"SARAgent: {e}")
            sar = SARAgentOutput()

        try:
            review = run_reviewer_agent(pp.paper, mol, bio, SynAgentOutput(), sar)
        except Exception as e:
            logger.warning("ReviewerAgent failed: %s", e)
            errors.append(f"ReviewerAgent: {e}")
            review = ReviewerOutput()

        try:
            glue = run_glue_agent(pp.paper, mol, bio)
        except Exception as e:
            logger.exception("MolecularGlueAgent failed")
            errors.append(f"GlueAgent: {e}")
            glue = GlueAgentOutput()

        status = "reviewed" if not errors else "extracted"
        paper_id = _persist(
            db_path,
            filename=pp.filename,
            n_pages=pp.n_pages,
            biblio=biblio,
            mol=mol, bio=bio, target=tgt, genus=genus, glue=glue,
            review=review, status=status,
        )

        result = PatentExtractionResult(
            paper_id=paper_id,
            filename=pp.filename,
            publication_number=biblio.get("publication_number") or publication_number,
            mol=mol, bio=bio, target=tgt, genus=genus, glue=glue, review=review,
            biblio=biblio, errors=errors,
        )
        if result_dir is not None:
            _save_result_json(result, result_dir)
        return result
    finally:
        pp.close()
