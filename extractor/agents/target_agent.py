"""TargetAgent — extract target protein info and PDB IDs from papers.

Identifies:
  1. Newly deposited PDB structures (from this paper)
  2. Cited/referenced PDB structures (from prior work)
  3. Target protein details (gene, organism, isoform/mutant)
  4. Best-guess UniProt ID and construct range

Uses text-only LLM call on the full paper text — no vision needed
since PDB IDs and target info are always in prose/methods sections.
"""
from __future__ import annotations

import logging

from ..llm import call_text
from ..loader import Paper
from .base import TargetAgentOutput, TargetRecord

logger = logging.getLogger(__name__)


TARGET_SCHEMA = {
    "type": "object",
    "properties": {
        "targets": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "gene_name": {
                        "type": "string",
                        "description": "Official gene symbol, e.g. 'FGFR2', 'NUAK1', 'JAK1'. "
                                       "Use HUGO/HGNC gene symbols when possible.",
                    },
                    "protein_name": {
                        "type": "string",
                        "description": "Full protein name, e.g. 'Fibroblast growth factor receptor 2'.",
                    },
                    "organism": {
                        "type": "string",
                        "description": "Species, e.g. 'Homo sapiens', 'Mus musculus'.",
                    },
                    "isoform_or_mutant": {
                        "type": "string",
                        "description": "Specific variant if mentioned: 'V565F', 'wild-type', "
                                       "'isoform 2', 'kinase-dead K72M'. Use 'wild-type' if "
                                       "no mutation is specified.",
                    },
                    "pdb_ids_new": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "PDB accession codes NEWLY DEPOSITED by this paper. "
                                       "These are typically mentioned as 'deposited in the PDB', "
                                       "'PDB code: XXXX', 'coordinates have been deposited', "
                                       "or listed in the Accession Codes section. "
                                       "4-character alphanumeric codes.",
                    },
                    "pdb_ids_cited": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "PDB codes CITED from prior publications. These appear "
                                       "in context like 'crystal structure (PDB: XXXX)', "
                                       "'based on the X-ray structure XXXX', 'docked into XXXX'. "
                                       "Do NOT include these as new depositions.",
                    },
                    "uniprot_id": {
                        "type": "string",
                        "description": "UniProt accession for the target protein. If stated "
                                       "in the paper, use that. If not stated, infer the most "
                                       "likely UniProt ID from gene name + organism.",
                    },
                    "construct_range": {
                        "type": "string",
                        "description": "Protein construct boundaries if mentioned, e.g. "
                                       "'residues 456-768', 'kinase domain', 'full-length'. "
                                       "Often found in methods/experimental section.",
                    },
                    "sequence_source": {
                        "type": "string",
                        "enum": ["paper", "pdb", "uniprot", "inferred"],
                        "description": "'paper' if the paper states the sequence/construct, "
                                       "'pdb' if derivable from a new PDB deposition, "
                                       "'uniprot' if the paper cites a UniProt entry, "
                                       "'inferred' if you are guessing from gene+organism.",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Any relevant context: co-crystallized ligand, "
                                       "resolution, expression system, etc.",
                    },
                    "page_num": {
                        "type": "integer",
                        "description": "Page where the most specific target info appears.",
                    },
                },
                "required": ["gene_name", "protein_name", "organism",
                             "pdb_ids_new", "pdb_ids_cited", "sequence_source"],
            },
        },
    },
    "required": ["targets"],
}


TARGET_PROMPT = """You are reading a medicinal chemistry paper. Extract ALL drug target
proteins studied in this paper.

For EACH target protein, provide:

1. **gene_name**: Official HUGO/HGNC gene symbol (e.g., FGFR2, NUAK1, JAK1, LRRK2).
   - For kinases, use the kinase gene name, not the substrate.
   - For receptors, use the receptor gene name (e.g., S1PR4, not "S1P receptor 4").

2. **protein_name**: Full name (e.g., "Fibroblast growth factor receptor 2").

3. **organism**: Usually Homo sapiens for drug targets. State explicitly.

4. **isoform_or_mutant**: If the paper tests specific mutants (V565F, G2019S),
   list each as a SEPARATE target entry. Use "wild-type" if no mutation specified.

5. **PDB IDs — CRITICAL DISTINCTION**:
   - **pdb_ids_new**: PDB codes NEWLY DEPOSITED by THIS paper. Look for phrases
     like "coordinates have been deposited", "accession code(s)", "PDB ID: XXXX"
     in the Data Availability or Accession Codes section near the end of the paper.
     Also check for "The atomic coordinates ... have been deposited in the Protein
     Data Bank". These are ALWAYS 4-character alphanumeric codes.
   - **pdb_ids_cited**: PDB codes from PRIOR publications, cited for reference.
     These appear as "crystal structure (PDB: XXXX)", "based on XXXX",
     "docking model using XXXX", "homology model built on XXXX".
   - If unsure whether a PDB is new or cited, put it in pdb_ids_cited.

6. **uniprot_id**: If the paper states a UniProt accession, use it. Otherwise,
   infer the canonical UniProt entry from gene_name + organism. For human proteins,
   this is typically the Swiss-Prot (reviewed) entry.

7. **construct_range**: Protein boundaries used in assays/crystallography,
   e.g., "residues 456-768 (kinase domain)". Found in Methods/Experimental.

8. **sequence_source**: How you determined the sequence info:
   - "paper" = paper explicitly states construct/sequence
   - "pdb" = derivable from a newly deposited PDB
   - "uniprot" = paper cites a UniProt entry
   - "inferred" = you guessed from gene + organism

IMPORTANT: Only include protein targets that the paper designs inhibitors/modulators
against. Do NOT include off-targets mentioned in selectivity panels unless they are
a major focus of the paper. Do NOT include reporter proteins (luciferase, GFP) or
housekeeping genes.

Paper text follows:
---
{paper_text}
"""


def run_target_agent(paper: Paper) -> TargetAgentOutput:
    """Extract target protein info from paper text."""
    # Gather all page text
    pages = []
    for p in range(1, paper.n_pages + 1):
        text = paper.page_text(p).strip()
        if text:
            pages.append(f"--- Page {p} ---\n{text}")

    paper_text = "\n\n".join(pages)

    # Cap at ~50k chars to stay within safe prompt range
    if len(paper_text) > 50000:
        paper_text = paper_text[:50000] + "\n\n[... truncated ...]"

    prompt = TARGET_PROMPT.format(paper_text=paper_text)
    result = call_text(prompt, schema=TARGET_SCHEMA)

    output = TargetAgentOutput()
    if not isinstance(result, dict):
        logger.warning("TargetAgent: non-dict result")
        return output

    for t in result.get("targets", []):
        if not isinstance(t, dict):
            continue
        gene = (t.get("gene_name") or "").strip()
        if not gene:
            continue

        # Create entries for new PDB depositions
        new_pdbs = t.get("pdb_ids_new") or []
        cited_pdbs = t.get("pdb_ids_cited") or []

        # If there are new PDBs, create one record per PDB
        if new_pdbs:
            for pdb in new_pdbs:
                pdb = pdb.strip().upper()
                if len(pdb) != 4:
                    continue
                output.targets.append(TargetRecord(
                    gene_name=gene,
                    organism=t.get("organism"),
                    uniprot_id=t.get("uniprot_id"),
                    pdb_id=pdb,
                    pdb_is_new=True,
                    protein_name=t.get("protein_name"),
                    isoform_or_mutant=t.get("isoform_or_mutant"),
                    sequence_source=t.get("sequence_source") or "pdb",
                    construct_range=t.get("construct_range"),
                    notes=t.get("notes"),
                    page_num=t.get("page_num"),
                ))

        # Also record cited PDBs (pdb_is_new=False)
        for pdb in cited_pdbs:
            pdb = pdb.strip().upper()
            if len(pdb) != 4:
                continue
            output.targets.append(TargetRecord(
                gene_name=gene,
                organism=t.get("organism"),
                uniprot_id=t.get("uniprot_id"),
                pdb_id=pdb,
                pdb_is_new=False,
                protein_name=t.get("protein_name"),
                isoform_or_mutant=t.get("isoform_or_mutant"),
                sequence_source="inferred",
                construct_range=t.get("construct_range"),
                notes=t.get("notes"),
                page_num=t.get("page_num"),
            ))

        # If no PDBs at all, still record the target
        if not new_pdbs and not cited_pdbs:
            output.targets.append(TargetRecord(
                gene_name=gene,
                organism=t.get("organism"),
                uniprot_id=t.get("uniprot_id"),
                pdb_id=None,
                pdb_is_new=False,
                protein_name=t.get("protein_name"),
                isoform_or_mutant=t.get("isoform_or_mutant"),
                sequence_source=t.get("sequence_source") or "inferred",
                construct_range=t.get("construct_range"),
                notes=t.get("notes"),
                page_num=t.get("page_num"),
            ))

    logger.info(
        "TargetAgent: %d target entries (%d with new PDB, %d cited PDB, %d no PDB)",
        len(output.targets),
        sum(1 for t in output.targets if t.pdb_is_new),
        sum(1 for t in output.targets if t.pdb_id and not t.pdb_is_new),
        sum(1 for t in output.targets if not t.pdb_id),
    )
    return output
