# OCSR Integration — Backfilling SAR Tables Lost to CLI Timeouts

## Problem

After the first full run on the `032626-69-6/` issue folder (48 papers), only 19 of 48 papers had any SAR compounds extracted. The gap was not paper content — most of the missing papers contain 20+ analogs in Markush R-group tables — but MolAgent losing vision calls to the 600s CLI timeout.

Root cause: the `claude --print` subprocess is rate-limited via a module-level semaphore (`_MAX_CONCURRENCY=2`). With MolAgent (4 row workers) + BioAgent + SynAgent all contending for slots in parallel, vision calls queued inside the CLI past the 10-minute per-call budget. A 600s timeout is not retried (per llm.py policy), so a hung call wastes 10 minutes and produces nothing.

## Approach

Hybrid: run a local OCSR model (MolDetv2 detector + MolScribe recognizer) as
 - (a) a **hint** included in the Claude vision prompt, and
 - (b) a **fallback** used when Claude vision hits the per-call timeout.

Not a pure replacement — Markush scaffolds + R-group column alignment + text-cell R-groups ("CH3", "H", "OMe") need table-aware reasoning MolScribe can't do. Claude vision remains the primary path; OCSR fills the gap when Claude doesn't respond.

## Components

### Dedicated venv for MolScribe

MolScribe pins `torch<2.0` and `timm==0.4.12`, which conflict with the main project's ML stack (boltz needs `torch>=2.2`). Installed into `/Users/Yvonne/.molscribe-env`:

```
python3 -m venv /Users/Yvonne/.molscribe-env
/Users/Yvonne/.molscribe-env/bin/pip install \
    "torch>=1.11,<2.0" "timm==0.4.12" \
    molscribe ultralytics huggingface_hub pillow
# Additional pins discovered during debugging:
/Users/Yvonne/.molscribe-env/bin/pip install "numpy<2"
/Users/Yvonne/.molscribe-env/bin/pip install "opencv-python<4.11" "opencv-python-headless<4.11"
```

Reason for numpy/opencv pins: torch 1.13 is incompatible with numpy 2.x, and opencv-python 4.13 requires numpy>=2.

### Worker process

`extractor/vision/_ocsr_worker.py` — runs inside the dedicated venv. Reads newline-JSON commands from stdin, emits newline-JSON responses on stdout. Keeps YOLO and MolScribe models warm across calls so startup cost is paid once per pipeline run.

Commands: `ping`, `detect`, `recognize`, `recognize_batch`.

Critical detail: all library stdout (ultralytics startup chatter, MolScribe progress, opencv warnings) must be redirected to stderr because stdout is the JSON channel. Implemented with `contextlib.redirect_stdout(sys.stderr)` around every model import and prediction call.

### Client

`extractor/vision/ocsr.py` — spawns the worker subprocess at `/Users/Yvonne/.molscribe-env/bin/python`. Thread-safe IPC serialized by a `threading.Lock`. Entry points:

- `detect_molecules(image_path)` → list of `{xyxy, conf}` boxes
- `recognize_smiles(crop_path)` → `(smiles, confidence)`
- `recognize_smiles_batch(paths)` → batched recognition
- `detect_and_recognize(image_path)` → detect + crop + recognize in one call
- `shutdown()` — clean worker teardown

### MolAgent wiring

`extractor/agents/mol_agent.py` — feature-flagged behind `EXTRACTOR_OCSR_HINTS=1`:

- `_ocsr_hint_for_scaffold()`: runs OCSR on the scaffold image crop, formats top candidates as hint text appended to the Claude prompt, and returns a validated fallback SMILES.
- `_ocsr_hint_for_row()`: same for per-row R-group strips.
- `_number_attachment_stars()`: renumbers bare `*` atoms to `[*:1]`, `[*:2]`, ... sequentially so MolScribe output is usable as RDKit scaffold with numbered attachment points.
- Scaffold vision call: timeout reduced from 600s → **240s**; on `LLMTimeoutError`, validate OCSR fallback via `_validate_scaffold_smi` (RDKit parse check), use it if valid.
- Per-row vision call: timeout reduced from 600s → **180s**; on `LLMTimeoutError`, return OCSR R-group fallbacks (empty strings if OCSR also failed).

## Validation

Ran `EXTRACTOR_OCSR_HINTS=1` against `structure-based-discovery-of-hs34-...pdf` (a paper that produced 0 compounds in the pre-OCSR run).

Result after 1h45m:
- **24 compounds** extracted (vs 0 pre-OCSR)
- 22 with valid canonical SMILES (HS12 and HS37 empty — both Claude and OCSR failed on those rows)
- 2 scaffolds (t1 coumarin-pyridine, t2 pyranopyridine)
- 191 assay rows, 32 ADME rows, 3 targets
- 3 figure compounds (HS1, HS21, HS34 including the title compound)

### Timeline of key events

| Time | Event |
|------|-------|
| 01:24:10 | p6 scaffold vision call starts |
| 01:28:32 | p6 scaffold times out at 240s |
| 01:28:33 | OCSR fallback produces valid scaffold SMILES — pipeline continues |
| 01:37:36 | p6 pass 1 complete: 14 HS labels (HS1-HS14), R1 column |
| 01:47:09 | Row HS12 times out, OCSR has no fallback → empty SMILES |
| 01:48:57 | p6 scaffold audit flags ring mismatch ([3,6,6,6] drawing vs [6,6,6] SMILES) |
| 01:49:04 | p8 scaffold cache hit — Claude's correct answer reused |
| 01:59:04 | p8 pass 1b (columns) times out at 600s → p8 table skipped |
| 02:03:13 | p9 scaffold OCSR fallback (MolScribe misread cyclopropyl as `[Pa]`) |
| 02:13:13 | p9 pass 1b times out at 600s → p9 table skipped |
| 02:17:23 | p10 scaffold OCSR invalid (disconnected fragment) |
| 02:26:38 | p10 recovered via existing global-pass scaffold fallback |
| 02:26:40 | p10 pass 1 complete: 7 HS labels (HS31-HS37), R1+R3 columns |
| 02:57:35 | MolAgent done: 2 scaffolds, 24 compounds |
| 03:07:35 | SARAgent times out (single 600s call, unrelated to OCSR) |

## Known Limitations

1. **MolScribe small-ring recognition.** On hs34 t1, MolScribe read the cyclopropanecarboxamide as propanamide (`CCC(=O)N`). All t1 compounds carry the wrong parent amide. R-group column variations are correct, but the fixed scaffold amide is off by one bond. Manual SMILES editing or a better OCSR model (MolParser 1.5, Uni-Parser when open-sourced) would fix this.

2. **MolScribe disconnected fragments.** Occasionally produces `scaffold.fragment` SMILES where the main ring system and a stray atom/group come out as separate components. These are caught by the `_validate_scaffold_smi` RDKit parse check and dropped.

3. **MolScribe exotic elements.** On one table, MolScribe read a cyclopropyl as `[Pa]` (protactinium). Passes RDKit parse but doesn't assemble meaningfully — the table then fails at R-group assembly.

4. **Pass 1b columns+labels calls still have 600s default.** When Claude queue is saturated, p8 and p9 tables were lost to 600s timeouts on column-header reads. Column headers are text-only (not structure), so OCSR cannot help — the fix is either a shorter timeout + retry or running MolAgent with lower concurrency.

5. **Text-only R-group cells.** MolDetv2 only detects drawn structures. When R-groups are written as text (e.g. "R1 = CH3"), OCSR has no fallback and the row fails if Claude times out. This is what happened on HS12.

6. **Global CLI queue saturation.** On a heavy paper (many figures, many tables), the 2-slot semaphore bottlenecks everything. SynAgent p3/p4/p5 scheme calls and SARAgent both hit 600s. Raising `CLAUDE_CLI_MAX_CONCURRENCY` would help but may trip the CLI's internal queue.

## Operational Notes

- `EXTRACTOR_OCSR_HINTS=1` gates the whole integration. Default off → pipeline behavior unchanged.
- First call spawns the worker and loads models (~15-20s cold start). Subsequent calls are fast (batched recognition < 2s for 10 crops).
- The worker is never warmed up preemptively because the ping-under-lock caused deadlock (non-reentrant `threading.Lock`).
- `shutdown()` should be called at pipeline end; currently isn't — orphaned worker processes die when the pipeline python exits.

## Files Added

- `extractor/vision/_ocsr_worker.py` — dedicated-venv worker
- `extractor/vision/ocsr.py` — client + IPC
- `extractor/agents/mol_agent.py` — modified (hint + fallback + shorter timeouts)

## Files Not Modified

- `extractor/llm.py` — unchanged; new imports (`LLMTimeoutError`, `call_vision`) used as-is
- All other agents — untouched; OCSR only affects MolAgent
