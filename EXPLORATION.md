# MedChem Extractor — Exploration Notes

> Scratchpad for design decisions, findings, and open questions while
> building the multi-agent extraction pipeline over the 29 J. Med. Chem.
> PDFs live in the project root.

---

## Goal

Build a multi-agent pipeline that reads each paper and produces:

1. **(a) Per-paper structured records** — molecules (SMILES), bioassay
   readouts, synthetic routes + conditions, SAR summaries. Stored in a
   SQLite database keyed by paper + compound ID.
2. **(b) Per-paper SAR summaries** — narrative of what changed and why,
   labeling each change as *target-context* (protein interaction) or
   *non-target-context* (solubility, metabolic stability, PK, etc.).
3. **(c) Cross-paper knowledge synthesis** — run separately after all
   29 papers are extracted, writes distilled insights to MemPalace.

---

## Agents

Mandatory flow: load paper → run (a) → run (b) → review → store →
(later) run (c) across all papers.

| Agent | Responsibility | Inputs | Outputs |
|---|---|---|---|
| **MolAgent** | Extract molecule SMILES. Handles SAR tables by reading scaffold + R-group columns (both are images) and assembling full molecules with RDKit. | PDF pages (vision) | compounds table rows, each with `paper_id`, `compound_id` (e.g. `t1-2a`), `smiles`, `scaffold_id`, `r_groups` |
| **BioAgent** | Label each compound with bioassay readouts (IC50, EC50, %inhibition, selectivity fold, etc.). | PDF pages (vision + text) | assays table rows |
| **SynAgent** | Extract synthetic route and reaction conditions, **level 1 (scheme overview) + level 2 (reagents, solvent, temperature, yield)**. | PDF pages (vision + text) | reactions table rows |
| **SARAgent** | (a) Join MolAgent + BioAgent + SynAgent outputs; (b) Summarize SAR, labeling changes as `target_context ∈ {true, false, mixed}`. | DB rows | sar_notes table rows |
| **ReviewerAgent** | Re-read the paper, verify each record, flag mismatches. | PDF + DB rows | review_flags table rows |
| **KnowledgeIntegrationAgent** | (Separate phase, runs once after all 29 papers are in the DB) Cross-paper synthesis → MemPalace. | Full DB | MemPalace entries |

Renamed from earlier plan: IntegratorAgent → **SARAgent** (does per-paper
(a)+(b)); KnowledgeIntegrationAgent is a separate agent for (c).

---

## Infrastructure decisions

### Storage: SQLite

- Built into Python (`import sqlite3`), **zero cost**, no server process.
- Single `.db` file on disk.
- Perfect for a batch-extraction pipeline over 29 papers.
- Schema candidates: `papers`, `compounds`, `scaffolds`, `assays`,
  `reactions`, `sar_notes`, `review_flags`.

### Cross-session memory: MemPalace 3.1.0

- Source: https://github.com/milla-jovovich/mempalace/tree/main
- Local-first, ChromaDB-backed, `KnowledgeGraph` + `Searcher` classes.
- Hierarchy: wings/rooms/halls/closets/drawers.
- **Installed** (pip install mempalace — some dependency warnings but works).
- **Role:** distilled cross-paper SAR insights from KnowledgeIntegrationAgent.
  Per-paper structured rows stay in SQLite; MemPalace holds the synthesized
  "wisdom" layer that can be recalled across sessions.

### LLM transport: `claude --print` subprocess (NOT the Anthropic SDK)

**Critical correction made earlier in this session:** I initially
recommended the `anthropic` Python SDK path. That was wrong for this
user's setup.

- User is on the **Claude Max plan**.
- `claude --print` subprocess (the CLI) uses the Max subscription quota → **$0 extra billing**.
- Setting `ANTHROPIC_API_KEY` would route through Console pay-as-you-go credits, which are **billed separately** from Max. Confirmed via
  https://support.claude.com/en/articles/11145838-using-claude-code-with-your-max-plan

**Therefore: extractor must use `claude --print` subprocess**, matching
the existing medchem_agent transport.

**Trade-offs of CLI path:**

| Feature | CLI (Max, $0) | SDK (API key, paid) |
|---|---|---|
| Parallelism | ✅ benchmarked 2.61x at N=3 | ✅ |
| Vision (images) | ✅ via prompt `@path` | ✅ |
| Native PDF input | **TO VERIFY** | ✅ via Files API |
| Structured outputs | ✅ via `--json-schema` flag (GA) | ✅ via `messages.parse()` |
| Prompt caching (explicit) | ❌ | ✅ |
| Batch API (50% discount) | ❌ | ✅ |
| Cost | $0 extra | pay-as-you-go |

### Compound ID format

`<source>-<label>`, where source is a short table/figure/scheme prefix:

- `t1-2a` — Table 1, compound 2a
- `t2-2p` — Table 2, compound 2p (PIM/MNK paper uses 2a–2o in table 1, 2p–2w in table 2)
- `fig5-1` — Figure 5, compound 1
- `sch2-13` — Scheme 2, compound 13

Rationale: papers renumber compounds per table, so a flat `1a, 2a`
namespace collides. Table-prefixed IDs stay unique within a paper.

Dedupe across tables/figures within a paper via canonical SMILES.

---

## Parallelism benchmark — parked but relevant

- File: `/Users/Yvonne/ARBRD4/medchem_agent/bench_parallel_cli.py`
- Runs `claude --print --model claude-opus-4-6` N=3 times, sequentially
  then in parallel via `ThreadPoolExecutor(max_workers=N)`.
- **Result: sequential 12.7s, parallel 4.9s, speedup 2.61x (near-ideal 3x).**
- Confirms we can parallelize per-paper agents (MolAgent ∥ BioAgent ∥ SynAgent)
  without rate-limit or auth-lock serialization.
- The medchem_agent advisor parallelization is parked; full focus is
  on the MedChem extractor.

---

## Key finding from paper peek (PIM/MNK paper)

**Paper:** `optimization-of-4-aniline-substituted-pyrido-3-2-d-pyrimidine-derivatives-as-pim-mnk-dual-inhibitors-with-antileukemia.pdf`

Used as the POC target. 18 pages.

**Text extraction via pdfplumber:**
- ✅ Reads prose ("isopropoxy replaced with cyclohexylmethoxy", "4-pyrazolyl vs 1H-pyrazol-1-yl")
- ✅ Reads scheme reagents (e.g., `(a) alcohol, Ph₃P, DIAD, dry THF, r.t.`)
- ✅ Reads figure references and compound labels
- ❌ **R-group table cells are drawn as 2D structure images.** Completely
  invisible to text extraction — they don't show up at all in the
  extracted text stream.

**Conclusion:** SAR table reconstruction **must** use vision on page
images. MolAgent's SAR-table pipeline is:

1. Find tables in the paper (page numbers).
2. Render those pages to images (pymupdf / `import fitz`).
3. Vision call: "Extract scaffold SMILES from header, R-group SMILES
   from each cell, and the compound-label-to-R-group map."
4. **Deterministically assemble** full molecule SMILES with RDKit
   (`ReplaceSubstructs` / `rdChemReactions`) — do NOT let the LLM
   hand-write the final SMILES. Vision reads fragments; RDKit assembles.
5. Canonicalize and dedupe.

`pymupdf 1.26.5` is installed for PDF → image rendering.

---

## Questions the user asked + resolutions

| Q | A |
|---|---|
| What is SQLite? Do we pay? | Built into Python, $0, single file, no server. |
| Where does MemPalace fit? | Only cross-paper wisdom layer, populated by KnowledgeIntegrationAgent. Per-paper rows stay in SQLite. |
| What are Claude Managed Agents? Useful here? | Server-hosted stateful agents with per-session containers. **Not a fit** — our extractor is a single-shot deterministic batch pipeline, not an open-ended multi-turn loop. Stick with `claude --print` subprocess. |
| Does MolAgent step B need computer-use? | **No.** "Vision" here means the Messages API reading images — it's a regular LLM call with an image content block. Computer-use is for desktop-control (mouse/keyboard on a live screen), which is unrelated. |
| Does the API key use Max quota — no extra billing? | **No.** `ANTHROPIC_API_KEY` is billed through Console pay-as-you-go, separate from Max. Stay on the CLI path. |

---

## Verification results (CLI path)

### 1. Native PDF attachment — ✅ NOT viable

`claude --print --model ... "... @paper.pdf ..."` — the CLI tries to use
its internal Read tool (which calls `pdftoppm`/poppler). In non-interactive
subprocess mode, it can't prompt for permission and refuses. Error:
> "I can't read the PDF without either `poppler` installed ... or
> permission to run Python/shell commands."

**Decision:** don't attempt to attach PDFs directly. Pre-render to PNG.

### 2. PNG attachment — ✅ works

`claude --print --model claude-opus-4-6 "... @/abs/path.png ..."` —
model sees the image and answers correctly. 17s at 200 DPI, no extra flags.

### 3. Structured output — ✅ works with right flags

Required flag combo:
```
claude --print \
  --model claude-opus-4-6 \
  --add-dir /dir/containing/images \
  --output-format json \
  --json-schema "$(cat schema.json)" \
  "prompt text with @relative_path.png" < /dev/null
```

The response is a JSON envelope; the parsed struct is at `.structured_output`.
Other useful fields: `.duration_ms`, `.total_cost_usd` (informational on
Max plan), `.usage.cache_read_input_tokens`.

**Gotchas discovered:**
- **`--json-schema` alone** (without `--output-format json`) → model
  answers in prose, schema is ignored.
- **Missing `--add-dir`** → CLI refuses to read the image with a
  permission-denied message, returns `is_sar_table: false` placeholder.
- **Missing `< /dev/null`** → CLI waits 3s on stdin with a warning. Not
  fatal, but polluting.
- **Use absolute `@path`** or `cd` into the dir and use relative `@name`
  with `--add-dir`. Absolute paths without `--add-dir` worked in one
  test but not another — stick with `--add-dir + cd + relative path`
  to be safe.

### 4. DPI sensitivity

Tested on the PIM/MNK Table 1 page with two DPIs:

| DPI | Dimensions | File | Latency | Accuracy |
|---|---|---|---|---|
| 200 | 1688×2225 | ~500KB | 35s | Hallucinated scaffold ("pyrrolo[2,3-b]pyridine" instead of correct "pyrido[3,2-d]pyrimidine"), guessed reference compounds wrong |
| 400 | 3375×4450 | 1.3MB | **252s** | ✅ correct scaffold `pyrido[3,2-d]pyrimidine`, ✅ correct labels `2a–2o, 1, eFT508, TP-3654`, ✅ 18 rows |

**Trade-off:** 400 DPI is 4× the pixels, ~7× the latency, but essential
for R-group legibility. SAR table pages MUST be high-DPI.

**Mitigation:** crop the table region out of the page before sending,
rather than sending the full high-DPI page. Cuts pixels dramatically
and keeps the relevant signal. To do: add a `crop_table_region()` helper
to `loader.py` — either manual bbox per paper or use pymupdf's
`page.get_textpage()` / `find_tables()` where it works.

### 5. Locked-in recipe for MolAgent vision calls

```python
def call_vision(prompt: str, image_path: Path, schema: dict) -> dict:
    """CLI path, Max plan, structured output."""
    dir_ = image_path.parent
    rel = image_path.name
    cmd = [
        "claude", "--print",
        "--model", "claude-opus-4-6",
        "--add-dir", str(dir_),
        "--output-format", "json",
        "--json-schema", json.dumps(schema),
        f"{prompt}\n\nImage: @{rel}",
    ]
    r = subprocess.run(
        cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        cwd=str(dir_), timeout=600,
    )
    envelope = json.loads(r.stdout)
    return envelope["structured_output"]
```

---

## Open items (to do next)

1. **Scaffold `extractor/`**:
   ```
   extractor/
     agents/
       mol_agent.py       # SAR-table vision + RDKit assembly
       bio_agent.py       # bioassay extraction
       syn_agent.py       # synthetic route + conditions (L1+L2)
       sar_agent.py       # (a) join, (b) SAR summary + target_context label
       reviewer_agent.py  # verify each record against PDF
       kintegration_agent.py  # cross-paper synthesis → MemPalace
     store/
       schema.sql         # SQLite DDL
       sqlite_store.py    # CRUD wrapper
       mempalace_adapter.py
     llm.py               # call_vision() + call_text() wrappers (CLI path)
     loader.py            # PDF → page PNGs (pymupdf) + text (pdfplumber)
     pipeline.py          # orchestration with ThreadPoolExecutor
     run.py               # CLI entrypoint: extract, review, integrate
     tests/
       test_pim_mnk.py    # POC: one paper end-to-end before scaling
   ```
2. **Implement SQLite schema** — `papers`, `compounds`, `scaffolds`,
   `assays`, `reactions`, `sar_notes`, `review_flags`.
3. **POC on PIM/MNK paper**, then scale to all 29.
4. **Dedupe by canonical SMILES** within a paper.
5. **KnowledgeIntegrationAgent** runs after all 29 papers are in the DB.
6. **Add table-region cropping to `loader.py`** to keep DPI high while
   minimizing pixel count — the 400-DPI full-page call took 252s;
   cropping the table region should bring it back under 60s.

---

## Related files

- `/Users/Yvonne/ARBRD4/medchem_agent/` — existing MedChemAgent project
  (knowledge-driven molecule optimization, advisor). Parked for now.
- `/Users/Yvonne/ARBRD4/medchem_agent/bench_parallel_cli.py` — parallel
  subprocess benchmark; kept as reference for the extractor's
  ThreadPoolExecutor design.
- `/Users/Yvonne/.claude/projects/-Users-Yvonne-ARBRD4/memory/project_medchem_agent.md` —
  auto-memory record of the medchem_agent project.
