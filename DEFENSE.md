# Live-defence preparation

Setup for every command: `. .\env.ps1` (sets `$PY`, `PYTHONPATH`, the HF cache).

## Live demo script (≈5 min)

```powershell
# 1. Corrected tokenizer analysis on new, pasted input (parity needs aligned lines)
& $PY partA/scripts/fertility_v1.py --tokenizer llama3-128k --parallel --text "eng=<paste>" --text "kan=<paste>"
& $PY partA/scripts/fertility_v1.py --tokenizer sarvam1 --corpus eng=partA/corpus/flores200/devtest/eng_Latn.txt --corpus tel=partA/corpus/flores200/devtest/tel_Telu.txt --parallel
#    "add this flag live": --nfc, --v0-lowercase and --v0-split-space already exist; --tokenizer accepts hf:<repo> / tiktoken:<enc>
# 2. Capacity + goodput, recomputed from the spec and log
& $PY partB/analysis.py | Select-String "kv_bytes_per_token|max_concurrent|goodput_A|goodput_B"
& $PY -c "import sys; sys.path.insert(0,'partB'); import analysis as A; print(A.max_concurrent(bytes_per_elem=1))"   # counterfactual
# 3. Regression tests (v0 defects fail on v0 behaviour, pass on v1)
& $PY -m pytest partA/tests partB -q
# 4. Reproduce v0's exact numbers, then flip one flag
& $PY starter_kit_original/fertility.py --corpus eng=starter_kit_original/corpus_sample/eng_sample.txt --corpus hin=starter_kit_original/corpus_sample/hin_sample.txt
```

## The 12 positions to defend (one line each, plus where the evidence lives)

1. **Confirmed bugs:** `split(" ")` (phantom words; kan −2.0% on FLORES, eng 0%) and `.lower()` (English tokens
   +2.9% to +3.5%, Indic 0%, so the ratio is understated). Both are in `partA/results/a2_ablations.md`, and each has
   a test. Mean-of-ratios is minor (≤ 1.4%).
2. **Harmless:** `random.seed` is dead code (stdout byte-identical without it). `add_special_tokens=False` is correct
   (True adds 21–24% on short lines). NFC is a no-op on the samples and ≤ 0.5% on FLORES gpt2.
3. **Metric is conceptually wrong:** fertility ratio = parity ÷ words ratio, an exact identity. Words per unit of
   meaning vary from 0.68× to 1.17× of English, so the error has a different sign per language (hin −15%,
   kan +36%).
4. **Why parity:** it is the only denominator that holds *meaning* constant. Cost is per token per request, and a
   request is a unit of meaning.
5. **Tokens ≠ serving cost:** decode time per token grows with context (KV read, Part B), context windows truncate,
   output phrasing differs from human translation, and the price per token depends on phase (prefill vs decode).
6. **KV arithmetic:** 2·28·8·128·2 = 114,688 B/token. 4096 tokens = 448 MiB. Pool = 22.08 − 8.4 − 1.6 = 12.08 GB,
   so 25.7 → 25 sequences.
7. **Theoretical vs practical:** 25.7 is the fluid limit; 25 are whole resident sequences. 13/13 log rows agree,
   preemptions = batch − 25, and the util plateau is 0.97 = 25 sequences.
8. **Anomaly:** batch 24→32 gives −13.9% reported throughput and +54.9% wall, with ITL only +6%. The resident set is
   capped at 25 and preempted sequences run as a second wave. The two-wave model gives 97.0 s vs 94.71 s measured;
   at batch 48 it leaves 29 s unexplained (thrashing hypothesis, testable).
9. **Goodput:** 24·512/61.16 = 200.9 tok/s, and 1607.4·512/4096 = 200.9 tok/s. The latency-only check
   (24·0.5005 + 511·0.09607 = 61.10 s) also agrees.
10. **Batch 48 ≈ 3200 is unsupported:** the log already has batch 48: 1298.5 reported and 162.3 generated tok/s.
    Above 25 sequences there is no KV memory.
11. **Part C:** (a) is bounded by what a local model can be *prompted* to produce, and the reviewer, not the GPU, is
    binding. (b) adds 3–11 s of unstreamable latency and still needs (a)'s data. (c) is cheapest to test and its
    day-1 result decides (a)'s feasibility.
12. **Biggest uncertainty:** we never measured FLM-4B's real tokenizer. If it behaves like sarvam1 (~1.2×) rather
    than the 128k analogue, the routing recommendation flips to "no routing needed".

## Counterfactuals: derived, not memorised

Numbers come from `partB/analysis.py` functions or a one-liner as noted. "cap" means whole 4096-token sequences.

| # | question | derivation | answer |
|---|---|---|---|
| 1 | KV precision halved (fp8)? | 2·28·8·128·**1** = 57,344 B; 12.08e9 / (4096·57,344) | cap **51.4 → 51**. Batch 32/48 no longer preempt. Model estimate for batch 48: ITL ≈ 97 ms, wall ≈ 74 s, ≈ 333 tok/s (needs a quality check of fp8 KV) |
| 2 | KV heads double (8→16)? | bytes/token ×2 = 229,376 | cap **12.9 → 12**. Batch 16 long would preempt 4 |
| 3 | Context doubles to 8192? | per sequence 8192 · 114,688 B = 896 MiB (939.5 MB) | cap **12** sequences of 8192 |
| 4 | `gpu_memory_utilization` 0.95? | pool + 0.03·24 GB = 12.80 GB | cap **27.2 → 27** |
| 5 | What if overhead were really 2.6 GB? | pool 11.08 GB → cap 23.6 | **The log refutes it**: batch 24 would need 101.8% of the pool, yet the log shows 0.93 and 0 preemptions |
| 6 | "24 GB" means GiB? | pool 13.71 GB → cap 29.2 | predicts util 0.82 at batch 24; the log says 0.93, so **rejected** |
| 7 | Was `kv_cache_util` measured at admission rather than peak? | prompt-only: 24·3584·114,688 / 12.08e9 | 0.82 ≠ 0.93 logged, so it is the **peak** (end of decode) |
| 8 | int8 weights (4.2 GB)? | pool 16.28 GB | cap **34.7 → 34**, and decode is faster (4.2 GB less read per step) |
| 9 | Long prompt 1024 instead of 3584 (sequences of 1536)? | 12.08e9 / (1536·114,688) | cap **68** |
| 10 | gen_len 1024 with prompt 3584: how misleading is `reported_tok_s`? | prompt share 3584/4608 | 77.8% of the counter is prompt tokens (vs 87.5% now) |
| 11 | Would the tokenizer conclusion change with graphemes instead of words? | llama3 hin: per-grapheme 3.87×, per-word 2.15×, parity 2.52× | The *ranking and ratios* change with every script unit. That is the point. The decision metric is parity. Graphemes are kept for within-language monitoring because they are NFC-invariant (ben: 81,693 clusters before and after NFC, while code points go 129,042 → 130,391) |
| 12 | Corpus is domain-specific (formal)? Production is chat? | romanised or code-mixed text tokenizes like Latin | Production parity is probably *lower* for romanised users. The method is unchanged; rerun on a production sample. The tokens-per-grapheme monitor plus the Latin-share trigger detect this |
| 13 | What if FLM's tokenizer looks like sarvam1 (~1.1–1.4×)? | — | Routing for cost is unnecessary; budget ≈ 1.2×. Memo step 1 (measure first) exists for exactly this |
| 14 | Rewriter adds only 100 ms? | my estimate is 3–11 s; 100 ms would need ≈ 10 tokens/reply at 10 ms/token | Latency stops being a reason against (b), but (b) still needs training pairs and meaning-drift checks, so it is still data/review-bound. The recommendation is unchanged unless a pretrained casual rewriter exists |
| 15 | Kannada reviewer rejects 30% of generated examples? | as meaning errors: 30% > 5% kill line. As data yield: 0.70 ≥ 0.20 floor; kn generation at yield 0.7 = 2000·300·8.86·(1 + 1/0.7) = 12.9M tokens ≈ 3.0 GPU-h | Prompt-only is **KILLED** for kn at day 5, and kn moves to SFT fallback. That is viable: a judge calibrated on 100 reviewer labels does the filtering, not the reviewer, and the cost is +100 judgments (ledger 27.5 h). It says nothing about ta/te/bn/mr, which stay formal |
| 16 | Reviewer takes 3 min/pair, not 1.5? | (30 h − 5 h rubric) × 20/h = **500** judgments; base plan needs 800 | Minimal plan: day-1 100, day-5 100 (50/lang, ±13.8 pp), final 300 (150/lang, ±7.3 pp) = 500, zero slack. No capacity for SFT judge calibration, so killed or gray languages launch formal. (a)'s audit (770 pairs = 38.5 h) is impossible, which reinforces (c) |
| 17 | `max_num_seqs=24` rerun gives 140 s, not 122 s? | prediction 122 ± 6 s | Prediction falsified. Waves are not independent (e.g. prefill of the second wave interferes). Revisit: compare `vllm:num_preemptions`, look at prefill scheduling |
| 18 | Why ratio of totals, not mean of per-sentence parity? | cost ∝ Σ tokens | A mean of ratios over-weights short sentences. It is reported separately as the median (p10–p90) distribution |
| 19 | Why trust FLORES alignment? | build asserts equal line counts = metadata rows | 8 × 1012 aligned lines, 0 duplicates, 0 dev/devtest overlap, sha256 in the manifest |
| 20 | kn scores 62% at day 5? | n = 100: ±9.5 pp; `gate(0.62, err, "day5")` → GRAY | Week 2 runs both arms: prompt iteration plus a kn-only LoRA (≤ 7.4 GPU-h generation, 0.6 GPU-h/epoch). A 50-pair head-to-head picks one; the final gate at n = 200 decides SHIP (≥ 70% and ≤ 3% errors) or formal launch |

## Known weak points (say them before they're asked)

- The served tokenizer was not measured; the 128k analogue is a proxy.
- The 29 s unexplained at batch 48 is a hypothesis with a test, not a finding.
- `e2e_ms_p95` > wall clock and the flat TTFT are unexplained log oddities; I did not use them.
- The Hindi glosses in `sample_alignment.tsv` are the AI agent's translation, not checked by a native speaker. The objective evidence for non-parallelism is the
  entity check.
- Part C reviewer speed (1.5 min/pair) and generation throughput (1.2k tok/s) are estimates. The day-1 experiment
  measures the first.
