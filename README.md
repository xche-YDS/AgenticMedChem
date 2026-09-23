

# AgenticMedChem — Multi-Agent Medicinal-Chemistry Extractor

> Agentic AI that works like a virtual medicinal chemist.

A multi-agent pipeline that reads medicinal-chemistry papers and patents (PDF)
and turns them into structured, training-ready data: compound SMILES, bioassay
readouts, synthetic routes, SAR rationale, target/PDB metadata, and
PROTAC/molecular-glue decompositions — written to SQLite and distilled into a
cross-paper knowledge layer.

The LLM calls run through the local Claude CLI (Max plan) — no API keys, no
pay-as-you-go. Vision-heavy SAR tables are read with a two-pass crop strategy,
with a MolScribe + MolDetv2 OCSR fallback for chemical structures.

<p align="center">
  <img src="docs/agent-teams.svg" alt="MedChem agent teams" width="900">
</p>

## Agent teams

```mermaid
flowchart TB
    PDF([📄 Paper / Patent PDF]) --> LOADER[loader<br/>render pages · extract text]

    LOADER --> EXTRACT

    subgraph EXTRACT["🔬 Extraction team — runs in parallel (ThreadPool)"]
        direction LR
        MOL[MolAgent<br/>SMILES · scaffolds · R-groups]
        BIO[BioAgent<br/>IC50 / EC50 / Ki · ADME]
        SYN[SynAgent<br/>schemes · conditions · yields]
        TGT[TargetAgent<br/>gene · UniProt · PDB IDs]
    end

    subgraph VISION["👁 Vision services"]
        direction LR
        TATR[table_detector<br/>TATR table bbox]
        OCSR[OCSR<br/>MolScribe + MolDetv2]
    end
    MOL -.uses.-> TATR
    BIO -.uses.-> TATR
    MOL -.fallback.-> OCSR

    EXTRACT --> DECOMP

    subgraph DECOMP["🧬 Decomposition team — TPD"]
        direction LR
        PROTAC[ProtacAgent<br/>warhead · linker · E3]
        GLUE[GlueAgent<br/>E3 · neo-substrate · ternary Kd]
    end

    subgraph REASON["🧠 Reasoning team — sequential"]
        direction LR
        SAR[SARAgent<br/>matched pairs · rationale]
        REV[ReviewerAgent<br/>verify vs PDF · flags]
    end

    EXTRACT --> REASON
    SYN --> RXN[reaction_processor<br/>join L1+L2 · reaction SMILES]
    RXN --> REASON

    REASON --> DB[(SQLite<br/>medchem.db)]
    DECOMP --> DB

    DB --> KINT[KnowledgeIntegrationAgent<br/>cross-paper synthesis]
    KINT --> MEM[(MemPalace<br/>distilled SAR wisdom)]

    MARKUSH[MarkushGenusAgent<br/>claim-1 generic formula]:::patent --> DB
    PDF -.patents only.-> MARKUSH

    classDef patent fill:#fde,stroke:#c69;
```

### What each agent does

| Team | Agent | Responsibility |
|------|-------|----------------|
| **Extraction** (parallel) | `MolAgent` | Compound SMILES via a two-pass crop flow for dense SAR tables; scaffold + `[*:N]` attachment points; RDKit `molzip` assembly. |
| | `BioAgent` | Bioassay readouts (IC50/EC50/Ki/%inh) and ADME, keyed to raw compound labels. |
| | `SynAgent` | Synthetic routes — Level 1 scheme drawing (vision) + Level 2 reagents/conditions (deterministic text parse). |
| | `TargetAgent` | Target protein, gene symbol, UniProt, and deposited/cited PDB IDs (text-only). |
| **Vision services** | `table_detector` | Microsoft TATR table detection/structure for high-DPI crops. |
| | `ocsr` | MolScribe + MolDetv2 optical chemical-structure recognition fallback. |
| **Decomposition (TPD)** | `ProtacAgent` | Splits bifunctional degraders into warhead + linker + E3 ligand. |
| | `GlueAgent` | Molecular-glue decomposition: E3 ligase, neo-substrate, ternary Kd, DC50/Dmax. |
| **Reasoning** (sequential) | `SARAgent` | Matched molecular pairs + authors' SAR rationale, labelled by `target_context`. |
| | `ReviewerAgent` | Re-reads the PDF and flags mismatches / missing data / suspected hallucinations. |
| **Synthesis post** | `reaction_processor` | Joins Level 1 + Level 2 reactions into training-ready reaction SMILES. |
| **Knowledge** | `KnowledgeIntegrationAgent` | Cross-paper synthesis of recurring SAR patterns into MemPalace. |
| **Patents** | `MarkushGenusAgent` | Captures the generic (Markush) formula + R-group definitions from claim 1. |

The per-paper flow is:
`load → (Mol ∥ Bio ∥ Syn ∥ Target) → SAR → Reviewer → Protac → SQLite`.
`KnowledgeIntegrationAgent` runs once across all papers.

## Repository layout

```
extractor/
  run.py              CLI entry point
  pipeline.py         per-paper orchestration (parallel + sequential stages)
  loader.py           PDF → pages + text
  llm.py              Claude CLI wrapper (text + vision), response cache
  agents/             the agent team (mol, bio, syn, target, sar, reviewer,
                      protac, glue, markush_genus, kintegration, reaction_processor)
  vision/             TATR table detection + OCSR (MolScribe/MolDet)
  store/              SQLite schema + writers (papers & patents)
  patents/            patent fetch + parse pipeline
  intel/              patent-watch monitor / digest / corpus
  tests/              smoke + per-agent probes
```

## Usage

```bash
# initialise the database
python -m extractor.run init-db

# extract a single paper
python -m extractor.run extract path/to/paper.pdf

# extract every PDF in a directory
python -m extractor.run extract-all --dir /path/to/papers

# cross-paper knowledge integration (→ MemPalace)
python -m extractor.run integrate

# status
python -m extractor.run status
```

Configuration via environment variables (see `extractor/llm.py`):
`CLAUDE_BIN`, `CLAUDE_MODEL`, `CLAUDE_CLI_MAX_CONCURRENCY`, `CLAUDE_CACHE_DIR`.

## Notes

- **No data in this repo.** Source PDFs, rendered page images, extracted result
  JSON, the SQLite databases, and all LLM response caches are git-ignored —
  this is code only.
- Design notes and benchmark rationale live in `EXPLORATION.md`; the OCSR
  fallback is documented in `extractor/OCSR_INTEGRATION.md`.
