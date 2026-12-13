# Lab notebook — The Audit

Chronological. Entries were written as work happened, not reconstructed afterwards. Times are local
(2026-12-13 onward). Each entry has: hypothesis → setup/command → result → interpretation → next.
Environment for every command: `. .\env.ps1` (Python 3.12.15, pinned deps in `requirements.txt`).

---

## E0 — 22:02 Reconnaissance and baseline reproduction

**Read:** assignment PDF, `fertility.py`, `REPORT_v0.md`, both sample corpora, `model_spec.md`, `bench_log.csv`.
Originals copied untouched to `starter_kit_original/`.

**Environment dead end:** `uv venv` worked, but the venv's `python.exe` is blocked by this machine's
Windows Application Control policy (os error 4551). Workaround: run uv's managed CPython 3.12 directly
and install pinned deps with `--target .pydeps`. Documented in `env.ps1`. System Python is 3.15, which I
avoided because tokenizer wheels are not reliably published for it.

**Baseline command:**
```
& $PY starter_kit_original\fertility.py --corpus eng=starter_kit_original/corpus_sample/eng_sample.txt --corpus hin=starter_kit_original/corpus_sample/hin_sample.txt --tokenizer gpt2
```
**Result:** eng 1.27 / 0.226, hin 7.45 / 1.579, "hin is 5.89x". Matches REPORT_v0 exactly
(`partA/results/baseline_original_gpt2.txt`). So the report's numbers are reproducible; the question is
whether they mean anything.

**First-read suspicions (hypotheses only, none yet claimed):**
1. `line.split(" ")` — double spaces yield empty "words" (eng line 7 and hin line 10 both contain `"  "`).
2. `line.lower()` — changes English text before tokenizing; production traffic is not lowercased.
3. `len(line)` counts code points, not graphemes; Devanagari matras/viramas are separate code points.
4. Mean of per-line ratios instead of ratio of totals.
5. `unicodedata.normalize("NFC")` — could alter Devanagari nukta letters (NFC composition exclusions).
6. `random.seed(1337)` — `random` is never used. Looks odd, probably harmless.
7. `add_special_tokens=False` — looks like it might undercount, probably correct.
8. Conceptual: tokens/word is not comparable across languages; "words" are not a constant unit of content.
9. Data: the corpora are described as parallel, but eng line 1 is about an airport and hin line 1 is about
   morning tea. They do not look parallel.
10. Scope: GPT-2 (50k vocab) is not the served model's tokenizer (`model_spec.md`: 128k vocab).

**Next:** isolate each one in its own experiment before claiming anything.
