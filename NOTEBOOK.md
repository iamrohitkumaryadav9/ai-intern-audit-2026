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

---

## E1 — Corpus acquisition (FLORES-200)

**Hypothesis:** FLORES-200 dev/devtest gives a clean, sentence-aligned eval set for eng/hin/kan/tam (+tel/mal/ben/mar
at no extra cost; ben/mar/tel are Part C languages).

**Command:** download `https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz` (sha256 `b8b0b767…11f6`), then
`python -I partA/scripts/build_corpus.py partA/corpus/raw/flores200_dataset.tar.gz partA/corpus`.
License checked on the upstream GitHub README (CC-BY-SA 4.0). The tarball README does not state it.

**Surprise / dead end:** my first build had a strict "no edge whitespace" assertion and **failed** on hin_Deva devtest
line 5. Investigation: stray leading/trailing ASCII spaces in Indic files only. mar_Deva has 184/1012 devtest lines,
kan_Knda 83, tel_Telu 30, hin_Deva 18, eng_Latn 0. These would add whitespace tokens to Indic languages only. Decision:
trim edge spaces and record the count per language. Internal double spaces are kept and counted: eng 0, kan 208/1012
lines. That count became direct evidence for E2.

**Second surprise:** NFC is *not* a no-op on FLORES. 93 hin lines and 609 ben lines change under NFC; eng changes 0.
This made me take the NFC line in fertility.py more seriously than I had planned. See E2.

**Result:** 8 languages × (1012 devtest + 997 dev) lines, aligned, 0 duplicates, 0 dev∩devtest exact overlap.
Manifest with per-file sha256 is in `partA/corpus/flores200/MANIFEST.json`.

---

## E2 — One-flag-at-a-time ablation of fertility.py

**Hypothesis:** each suspicion from E0 either moves the reported numbers (a defect) or it does not (harmless).
Only a measured delta counts.

**Setup:** `analyze_v0` is a parameterised copy of the original. With default flags it is **asserted equal** to the
untouched original module's `analyze()` on both samples, then exactly one flag is flipped per row.
**Command:** `& $PY partA/experiments/a2_ablations.py` → `partA/results/a2_ablations.{md,json}`.

**Results (samples, gpt2; hin/eng fertility ratio, v0 = 5.89×):**
- `split()` instead of `split(" ")`: eng +1.4%, hin +2.0%, ratio 5.92×. On FLORES the effect is language-skewed:
  eng +0.0%, kan **+2.0%** (377 phantom empty "words"), tam +0.5%, ben +0.4%. **Survives as a bug**, but small.
- no `lower()`: eng −2.8% (FLORES −3.3%), Indic unchanged, ratio **6.06×**. Lowercasing *adds* English tokens because
  the vocab is cased. **Survives**: it measures text that is never served, and the bias is one-sided.
- no NFC: samples **exactly unchanged** (0 lines differ). FLORES gpt2 tok/word hin −0.1%, ben −0.5%.
  **Hypothesis rejected as a bug**: harmless for the reported numbers, ≤0.5% on real data.
- `random.seed(1337)` removed: stdout byte-identical, and `random.` occurs once in the file. **Harmless dead code.**
- `add_special_tokens=False` → True (xlmr): tok/word eng 1.283→1.550 (+21%), hin 1.415→1.751 (+24%). So `False` is
  **correct**: special tokens are a fixed per-request cost, and including them inflates short lines most.
- graphemes instead of code points: Indic tok/char **+53% to +60%**, English 0%. hin/eng tok/char goes from 7.0× to
  10.8×. So the report's "tok/char agrees with tok/word" depends entirely on an arbitrary definition of "character".
- ratio of sums instead of mean of ratios: ≤1.4% everywhere. Minor.

**Biggest surprise:** on the same FLORES text, xlmr gives hin/eng fertility **1.05×** where gpt2 gives **6.11×**.
REPORT_v0's "property of the script, not the tokenizer" is directly falsified.

**What changed in my understanding:** the code bugs are each only 1–3%. The large distortions are (a) the choice
of tokenizer and (b) the denominator. FLORES true word counts differ a lot for the same content: eng 21,901,
hin 25,643 (+17%), kan 16,100 (−26%), tam 16,775 (−23%). So tok/word ratios can't be cost ratios.
**Next:** check whether the sample corpora are actually parallel, then do A3 with a content-constant denominator.

---

## E3 — Are the v0 samples parallel?

**Hypothesis:** REPORT_v0 calls the samples parallel line-by-line. If they are not, every cross-language number
from them compares different content.

**Command:** `& $PY partA/experiments/a2_sample_parallelism.py` → `partA/results/a2_sample_parallelism.json`.

**Result:** 0 of 9 English named entities or acronyms (NASA, ISRO, GPU, MG Road, March, Thursday, airport, Quarterly
Review, coffee) occur in the Hindi file in any Devanagari spelling. By my own reading of the Hindi (glosses in
`sample_alignment.tsv`; a native speaker should confirm), 5 of 10 Hindi lines have an English counterpart anywhere,
and only 1 is on the same line. gpt2 tokens hin/eng: all lines 4.78×, matched pairs only 5.15×.
**Interpretation:** confirmed, not parallel. The 10-line samples can't support any cross-language ratio.
The magnitude (≈8%) is less important than the fact that the comparison is undefined.

---

## E4 — A3 corrected analysis, 6 tokenizers × 8 languages

**Hypothesis:** if the denominator holds *content* constant (parallel sentences), the language "premium" depends
mainly on the tokenizer, not the script. Script-unit denominators (word, grapheme, byte) give different and
mutually inconsistent answers.

**Command:** `& $PY partA/scripts/analyze.py` (≈2 min) → `partA/results/a3_results.md`, `a3_metrics.csv`, `a3_sensitivity.csv`.

**Result (parity = tokens(L)/tokens(eng) on the same 1012 sentences):** gpt2 hin 7.41, kan 13.59, tam 15.54.
llama3-128k hin 2.52, kan 8.86, tam 7.65. o200k 1.57–1.98. xlmr 1.22–1.38. muril 1.01–1.20. sarvam1 1.07–1.36.
Paired-bootstrap 95% CIs are ±1–2% of the estimate. The dev split replicates within 0.03 in almost every cell.
*[Corrected in E6: this was eyeballed and overstated. The true figure is 32/42 cells within 0.03, all within 2.6% relative.]*

**Surprises:**
1. v0 *understated* Hindi even for its own tokenizer: gpt2 parity is 7.41×, not 5.89×.
2. Fertility ratio ≠ parity, and the error changes sign by language. gpt2 hin fertility ratio 6.33 vs parity 7.41
   (understates by 15%); kan 18.48 vs 13.59 (overstates by 36%). Exact identity: fertility ratio = parity ÷ words ratio.
   Words per same content: hin 1.17×, kan 0.74×, mal 0.68× of English.
3. tok/byte ranks Indic as *better* than English for good tokenizers (xlmr 0.11 vs 0.23), because Indic code points
   are 3 bytes. tok/grapheme ranks Indic about 2× worse even for muril, whose parity is about 1.1. So every
   script-unit denominator gives a different answer.
4. **NFC sensitivity is tokenizer-dependent.** It's ≤1% for gpt2/xlmr, but sarvam1 Bengali parity goes from 1.28 to
   1.12 (−13%) under NFC (609/1012 ben lines carry precomposed nukta letters). This refined my E2 verdict: the NFC line
   is harmless *for v0's numbers*, but normalisation policy must match the production pipeline.
5. muril maps 131 Telugu tokens to [UNK]. That undercounts slightly, but it's an encoder tokenizer anyway.
6. Grapheme segmentation is script-dependent: GB9c joins Devanagari conjuncts but not Kannada ones (`ಕನ್ನಡ` → 4
   clusters). So "grapheme" is not even a uniform unit across Indic scripts.

**Decision metric (provisional, to be challenged in the review):** token parity vs English on parallel text,
measured with the *production* tokenizer. The served model's tokenizer is not available; llama3-128k is the
closest open analogue, labelled as such everywhere.
**Next:** regression tests (12 written, 12 pass), then Part B.

---

## E5 — Part B from the spec alone, then against the log

**Hypothesis 1:** KV bytes/token = 2·28·8·128·2 = 114,688 B, and the pool = 24·0.92 − 8.4 − 1.6 = 12.08 GB, so
25 sequences of 4096 tokens fit.
**Command:** `& $PY partB/analysis.py` → `partB/results/`.
**Result:** survives. 13/13 `kv_cache_util` values match within 2-dp rounding. Preemptions are 7 = 32−25 and
23 = 48−25. The 24 GiB alternative predicts 0.82 at batch 24 against 0.93 logged, so it is rejected.

**Dead end / my own bug:** my first run showed "mismatches" on the short-prompt batch-32/64 rows. The cause was my
code: I applied the 25-sequence cap (valid only for 4096-token sequences) to 768-token sequences, whose capacity is
137. After fixing it to a per-row capacity, every row matches. I'm recording this because it is exactly the
kind of error that would have produced a false "anomaly".

**Fact-check that changed a number I almost wrote:** I had assumed vLLM's default block size is 16. vLLM main's
`config/cache.py` says `DEFAULT_BLOCK_SIZE = 64` (and `DEFAULT_GPU_MEMORY_UTILIZATION = 0.92`, matching the spec).
It doesn't change any result, because all lengths here are multiples of 64, but I would have stated it wrongly.
I also verified the metric name `vllm:num_preemptions` in `vllm/v1/metrics/loggers.py`.

**Hypothesis 2 (B3):** `reported_tok_s` includes prompt tokens. It survives on all 13 rows to within 0.03%.
Batch-24 goodput is 200.9 tok/s by both wall clock and counter rescaling.

**Hypothesis 3 (B2):** the batch 24→32 drop is caused by preemption once the KV pool holds 25. It survives for
batch 32: the two-wave model gives 97.0 s against 94.71 s measured. **It only partly explains batch 48:** 122.3 s
predicted against 151.41 s measured, leaving 29 s unexplained. I left this as an open hypothesis (thrashing) with a
falsifiable B4 prediction rather than forcing a fit.

**Surprise:** a single effective bandwidth of 191–200 GB/s explains `itl_ms_p50` on all 13 rows. So decode is
bandwidth-bound and the pre-cliff sub-linearity is the KV-read term, not a scheduler problem.
Also, wall ≈ N·TTFT + (gen−1)·ITL on the 11 non-preempted rows, which suggests serialised prefill.

**Unreconciled:** e2e_p95 > wall clock on 12/13 rows, and TTFT is flat with batch. I flagged these and did not
use them for any conclusion.

**Proposed change:** `max_num_seqs=24`. Predicted from measured rows: batch-48 goodput +24%. Honest trade-offs:
0% gain at batch 32, and a worse p95 for the second wave.

---

## E6 — Write-ups, and corrections caught while writing them

Writing the Part A docs forced me to re-derive every number from the JSON/CSV instead of from memory. That caught
four errors, all of them mine:
1. **Replication overstated (E4).** I had written "dev replicates within 0.03 in almost every cell". Computed from
   `a3_metrics.csv`, only 32/42 cells are within 0.03. The true bound is **2.6% relative** in all 42 cells; the worst
   is sarvam1 kan at 1.22 vs 1.25. E4 is marked corrected.
2. Lowercasing inflation on FLORES is **+3.5%**, not the +3.4% I typed from the rounded table.
3. Part B "e2e_p95 > wall clock on 11/13 rows" is actually **12/13**.
4. **Part C:** "a 2% audit of hi+kn = 480 pairs" was wrong. 2% of 4,000 is 80. I replaced it with a meaningful
   quantity: ±5 pp defect-rate precision needs 385 pairs/lang = 770 pairs = 19.2 h, i.e. 64% of the reviewer budget.
   This *strengthens* the case against (a). `partC/arithmetic.py` now reproduces every memo number.

**Two new latent v0 issues, found by accident:** I wrote a probe file with PowerShell 5.1, which silently added a
BOM. That showed (i) v0 raises `ValueError` on text containing `<|endoftext|>`, and (ii) a BOM survives `str.strip()`
and costs 3 gpt2 tokens. Neither affects any reported number, because the samples and FLORES have no BOM or special
strings. So I list them as latent robustness issues, not counted findings. v1 is fixed (`utf-8-sig`,
`disallowed_special=()`) and two tests were added (21/21 pass).

**Part C reasoning:** I identified the reviewer (2/6 languages, 30 h) as the likely binding constraint early on.
I ran the GPU arithmetic to check that the GPU wasn't *also* binding: ≈10 GPU-h of generation and ≈2.4 GPU-h per
epoch, so it isn't. The decisive point was that with no API, synthetic casual data must come from a local model
*prompted* to be casual. So (a) is bounded by (c), and (c)'s day-1 result is also (a)'s feasibility test. Choice:
(c), with a pre-committed fallback to (a) for hi+kn only. For (b), the Part A parity numbers turned "adds latency"
into a number: +3 s per reply for Hindi and +11 s for Kannada, unstreamable. That was the clearest link between
Part A and Part C.

---

## E7 — 22:25–22:35 Clean reproduction and adversarial review

**Hypothesis:** every generated file is a deterministic function of the tarball, the pinned tokenizers and the code.
**Command:** `.\reproduce.ps1` (deletes corpus and results, rebuilds everything, runs the tests), run twice, then `git status`.
**Result:** the first run differed in exactly one file, `baseline_original_gpt2.txt`. The content was identical; only
line endings and BOM differed, because I had captured it with PowerShell's `Tee-Object` and later with `Out-File`.
I fixed this by capturing the baseline with Python (UTF-8, LF). Second clean run: **zero diff**, 21/21 tests pass.

**Hostile-reviewer pass (claims I changed or weakened):**
- Part C: "SFT data can't be better than its generator" is false as stated, because best-of-n filtering can beat
  the generator's average. The correct claim is that (a) is bounded by the generator's *best* outputs and our
  ability to *filter* them, and filtering kn needs the scarce reviewer. I rewrote the inference and the kill
  criterion, and added "acceptable-sample yield" as a day-1 output. I also trimmed the memo from 925 to 798 words
  to stay at one page.
- A4 memo: "points the wrong way" was rhetorical. It now says precisely: it overstates Hindi and understates the
  Dravidian languages and Bengali.
- corrected_analysis: the kan/eng per-byte ratio is 3.12 from the CSV, not the 3.11 I had computed from rounded cells.
- DEFENSE counterfactual #3: 8192 × 114,688 B = **896 MiB**, not "917.5 MiB".
- I confirmed grapheme counts are NFC-invariant on FLORES ben/hin (81,693 and 85,957 clusters, unchanged), while code
  points are not. That is the justification for the production monitoring metric, now evidenced rather than assumed.

**Still open (deliberately not resolved by assertion):** the 29 s unexplained at batch 48 (B4 tests it); the
served tokenizer is unmeasured; the e2e_p95 > wall-clock oddity in the log.

---

## E8 — 22:40–22:55 Targeted final review (triggered by my own review of Part C)

**Hypothesis (mine, from reading the memo):** (1) Part C prices a six-language SFT but recommends a two-language
fallback. (2) There is no rule for results between the 55% kill and 70% ship lines.
**Both confirmed.**

`partC/arithmetic.py` now has `sft_scenario(langs, yield_)`, `gate(win, err, stage)` and `reviewer_ledger(k)`.
`partC/test_partC.py` adds 17 tests, including every gate boundary.
**Command:** `& $PY partC/arithmetic.py`; `& $PY -m pytest partA/tests partB partC -q` → **38 passed**.

| item | before | after | why |
|---|---|---|---|
| SFT data, six languages | 12k pairs × 3.6k (mean parity rounded to 6) = 43.2M tokens | 2000 × 600 × Σparity = **43.06M** (≈10.0 GPU-h generation, 2.42 GPU-h/epoch) | rounding removed; now labelled "rejected option" |
| SFT data, **fallback hi + kn** | not computed (the 43M figure was implied) | 2000 × 600 × (2.52 + 8.86) = **13.66M** tokens, 3.16 GPU-h generation, 6·4.2e9·13.66M = 3.44e17 FLOP = **0.77 GPU-h/epoch** (kn only: 10.63M, 0.60) | the recommendation and its arithmetic must describe the same plan |
| best-of-n filtering in the kill path | not costed | at yield 0.2: generation = 2000·300·Σp·(1 + 1/0.2) = **40.97M = 9.48 GPU-h**; training unchanged | filtering multiplies generation, not training |
| day-1 eval sweep | "≈2 GPU-h" (never derived) | 50·4·120·Σp = 0.86M tokens = **0.20 GPU-h** | unsupported number, 10× too high |
| gray zone 55–70% | undefined | day 5: KILL / PASS / GRAY. GRAY runs prompt iteration and that language's SFT in week 2, plus a 50-pair head-to-head. Final gate: SHIP only at ≥ 70% and ≤ 3%, otherwise formal | every outcome now maps to an action (tested) |
| kill scope | "kill if kn < 55% → SFT on hi + kn" | per language; SFT only for the failing/gray language | the old rule trained Hindi on a Kannada failure |
| success-gate lower bound | "≥ 70% (lower 95% bound > 60%)" | "≥ 70% (implies lower bound ≥ 63.6% at n = 200)" | the second condition was redundant |
| reviewer ledger | 800 judgments + 5 h, fallback labels not budgeted | 0 / 1 / 2 languages in fallback = 25.0 / 27.5 / **30.0 h** | the worst case uses all slack; now stated |
| DEFENSE #16 (3 min/pair) | "600 judgments; cut final to 150/lang" | (30 − 5) × 20 = **500**; the old fix still needed 700; minimal plan 100 + 100 + 300 = 500 | the old answer didn't fit its own budget |
| DEFENSE #15 (30% rejected) | "must *review* 1.43N pairs, infeasible" | kn KILLED at day 5; SFT viable at yield 0.7 (12.9M tokens, 3.0 GPU-h, +100 labels) | contradicted the memo's judge-filtering procedure |
| A4 memo context | "≈460 English tokens" for bn + Dravidian | 4096/parity = kn 462, mal 458, tel 494, tam 536, bn 711 → "460–710" | 460 was only true for kn/mal |
| A4 memo / A3 capacity | "only ≈2.8 Kannada contexts per L4" | "≈8.9× fewer equal-content conversations, in KV-memory terms; content over ≈460 doesn't fit" | contradicted "doesn't fit at all" two lines earlier |
| A4 routing threshold | "threshold ≈3×" | marked as a policy choice: any cut in (2.80, 5.76) gives the same split | it was presented as if derived |
| Part B trade-off | "p95 ends near 122 s instead of the logged 105.4 s" | no comparison with `e2e_ms_p95` | the same file declares that column unreliable |

Part C memo length: 798 → 925 words. The added decision procedure costs about 130 words; I judged it required.

**Packaging and portability:** `env.ps1` hard-coded my absolute user path. It now resolves Python with
`uv python find 3.12` (verified: Python 3.12.15, 38/38 pass).
**Not changed:** the personal declaration in AI_USAGE.md is left blank for me to write. No native-speaker validation
has been done or claimed; the Hindi glosses remain marked as unverified.

---

## E9 — 2026-12-16 Part C memo page-length check

**Hypothesis:** the Part C memo fits the brief's one-page limit. E7 and E8 judged this from word counts only.
**Experiment:** rendered both memos to A4 (10 pt body, 9 pt tables, 15 mm margins) and counted pages.
**Result:** rejected for Part C: 2 pages. The A4 memo is 1 page. Rendering also showed that the day-5 gate bullets
collapsed into one paragraph, and that "<language>" was swallowed as an HTML tag.
**Revision:** tightened the wording and fixed both formatting bugs. Part C is now 1 page. No threshold, recommendation
or arithmetic changed.
