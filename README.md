# The Audit — submission

An audit of `REPORT_v0.md` (the originals are untouched in `starter_kit_original/`) before leadership acts on it.

## Headline findings

**Part A — tokenizer.** v0's "Hindi costs 5.89× English" comes from GPT-2 (not our 128k-vocab tokenizer), from ten
sentence pairs that are not translations of each other, and from tokens-per-word, which doesn't hold content
constant. On FLORES-200 (1012 aligned sentences × 8 languages), the cost of saying the same thing relative to
English (**parity**) is 2.5× for Hindi but 5.8–8.9× for Bengali and the Dravidian languages, using an open 128k
analogue of our tokenizer. With Indic-optimised tokenizers it is 1.0–1.4×. The two v0 code bugs are real but small
(≈1–3.5% each). The big errors are conceptual. Three suspicious-looking lines are measured to be harmless.
→ `partA/README.md`, `partA/corrected_analysis.md`, `partA/memo.md`.

**Part B — capacity.** KV = 114,688 B/token, so 25 concurrent 4096-token sequences fit per L4. This matches the
log's `kv_cache_util` on 13/13 rows and its preemption counts exactly (7 = 32−25, 23 = 48−25). `reported_tok_s`
counts prompt tokens. Honest batch-24 goodput is **200.9 generated tok/s** by two independent methods. The log's own
batch-48 row (162 tok/s generated) refutes the "batch 48 ≈ 3200 tok/s" claim. → `partB/calculations.md`.

**Part C — casual register.** Prompt-engineering, gated per language (PASS / GRAY / KILL at day 5, SHIP / formal at
week 3), with a pre-committed LoRA-SFT fallback only for whichever of Hindi / Kannada misses the gate (0.77 GPU-h/epoch
for both). The binding constraint is a reviewer who can verify 2 of 6 languages, not the GPU.
→ `partC/memo.md`.

## Layout

```
NOTEBOOK.md          chronological lab notebook (graded)
AI_USAGE.md          honest account of AI assistance and AI errors caught
DEFENSE.md           live-demo script, positions, 20 derived counterfactuals
reproduce.ps1        clean rebuild of every generated file + tests
partA/  README.md (A1 corpus, A2 audit table) · corrected_analysis.md (A3) · memo.md (A4)
        scripts/ experiments/ tests/ results/ corpus/flores200/ (+MANIFEST.json)
partB/  calculations.md (B1–B4) · analysis.py · test_partB.py · results/
partC/  memo.md · arithmetic.py · test_partC.py
starter_kit_original/  the supplied files, unmodified
```

## Setup (Windows, as used here)

```powershell
# Python 3.12 (uv-managed). Deps go into .pydeps because this machine's Application Control
# policy blocks venv python.exe copies. On other machines a normal venv works.
uv python install 3.12
uv pip install --python (uv python find 3.12) --target .pydeps -r requirements.txt
. .\env.ps1            # sets $PY (via `uv python find 3.12`, or $env:PY312 if set), PYTHONPATH, HF_HOME
```
Tokenizer files are downloaded from Hugging Face at pinned revisions on first use (no model weights).

## Reproduce everything

```powershell
.\reproduce.ps1        # downloads FLORES-200 if absent (sha256-checked), rebuilds corpus + all results, runs tests
git status             # expect: no changes (verified: two consecutive clean runs, zero diff)
```
Individual steps are listed inside `reproduce.ps1`. Measured runtime: about 2.5 min on a laptop CPU. No GPU needed.

## Tests

`& $PY -m pytest partA/tests partB partC -q` gives **38 passed**. They cover:
- one regression test per confirmed v0 defect, and one per "harmless" verdict;
- corpus integrity (sha256 + alignment);
- hand re-derivations of the Part B numbers;
- the Part C SFT scenarios, the gate decision procedure at every boundary, and the reviewer ledger.

## Plan vs actual

The brief suggests about 10 hours over 3 days:
- Day 1: recon, baseline, corpus, A2.
- Day 2: A3, A4, Part B.
- Day 3: Part C, documentation, defence preparation.

The actual work was done in one AI-agent-assisted session on 2026-12-13, in that same phase order. The notebook
timestamps show this. See `AI_USAGE.md`.

## Data attribution

`partA/corpus/flores200/` is derived from FLORES-200 (NLLB Team et al., Meta AI), licensed CC-BY-SA 4.0. The only
modification is trimming leading and trailing spaces (counts in `MANIFEST.json`). The derived files are shared
under the same license.
