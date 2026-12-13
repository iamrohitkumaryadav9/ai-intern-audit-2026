# Part B — Capacity reconciliation

Every number here is produced by `python partB/analysis.py` (stdlib only) from `model_spec.md` and
`bench_log.csv`. Output: `partB/results/partB_results.json` and three CSVs. Tests: `partB/test_partB.py`.
Units: GB = 10⁹ bytes, MiB = 2²⁰ bytes.

## B1 — KV cache per token and maximum concurrency

**(a) KV bytes per token, exactly.** Each layer stores one K and one V vector per KV head, per token. Under GQA only
the 8 KV heads are cached, not the 24 query heads.

```
bytes/token = 2 (K,V) × 28 layers × 8 kv_heads × 128 head_dim × 2 B (fp16)
            = 114,688 B/token  (= 112 KiB/token)
```
Dimensional check: [tensors] × [layers] × [heads] × [elements/head] × [B/element] = B per token.
d_model = 3072 = 24 × 128 is consistent with the spec. If you mistakenly used the 24 Q heads you would get 344,064 B,
which is 3× too high.

**(b) Concurrent 4096-token sequences.**

| term | value | source |
|---|---|---|
| GPU memory × `gpu_memory_utilization` | 24 GB × 0.92 = 22.08 GB | spec |
| − weights | 4.2e9 params × 2 B = 8.40 GB | spec (fp16) |
| − non-KV runtime overhead | 1.60 GB | spec ("assume ~1.6 GB") |
| = KV pool | **12.08 GB** | |
| KV per 4096-token sequence | 4096 × 114,688 = 469,762,048 B = 448 MiB | |
| sequences | 12.08e9 / 469.76e6 = **25.7 → 25 whole sequences** | |

- **Theoretical vs practical.** 25.7 is the fluid limit. In practice it is **25**, because a sequence needs its whole
  KV resident. The vLLM block granularity doesn't change this: 512, 768, 3584 and 4096 are multiples of both 16 and
  64 (vLLM's default block size is 64 on current main; I checked the source because I had assumed 16). So there is
  no partial-block waste in this benchmark. In mixed production traffic, where sequences finish at different times,
  more than 25 *requests* can be in flight. But 25 is the number of sequences that can all reach 4096 tokens at
  once without preemption.
- **Sensitivity:** if "24 GB" meant 24 GiB, the pool is 13.71 GB and the result is 29.2 sequences. If
  `gpu_memory_utilization` were 1.0, it is 29.8. The log decides between these (below).

**Check against the log** (`results/B1_log_check.csv`). The predicted peak `kv_cache_util` is
`min(batch, capacity) × (prompt+gen) × 114,688 / 12.08e9`:

| batch, prompt | logged util | predicted | logged preempted | predicted preempted |
|---|---|---|---|---|
| 16, 3584 | 0.62 | 0.622 | 0 | 0 |
| 24, 3584 | 0.93 | 0.933 | 0 | 0 |
| 32, 3584 | 0.97 | 0.972 (25 resident) | **7** | **7** = 32 − 25 |
| 48, 3584 | 0.97 | 0.972 (25 resident) | **23** | **23** = 48 − 25 |
| 64, 512 | 0.47 | 0.467 | 0 | 0 (capacity 137 at 768 tokens) |

All **13/13 rows** match within the log's 2-decimal rounding. The batch-24 row implies a capacity of 25.67–25.95
sequences, against 25.7 predicted. The 24 GiB reading predicts 0.82 at batch 24, but the log says 0.93, so it is
rejected. The plateau at 0.97 = 25 × 4096 / (12.08e9 / 114,688) is exactly 25 full sequences resident. The analysis
and the log agree, so I found nothing to explain away.

## B2 — The long-context anomaly

**What is anomalous.** Rows 12→13 (`prompt_len=3584`, batch 24→32): with 33% more requests, `reported_tok_s`
**falls** from 1607.4 to 1384.0 (−13.9%). Generated-token goodput falls from 200.9 to 173.0 tok/s. `wall_clock_s`
jumps from 61.16 to 94.71 s (+54.9%), but `itl_ms_p50` only rises from 96.07 to 101.79 ms (+6%). At batch 48 it gets
worse: 1298.5 reported, 162.3 goodput, 151.41 s wall. Per-step decode speed is essentially unchanged; what grows is
the time during which not all requests are decoding.

**Mechanism, row by row:**
1. *KV capacity, not compute, is the binding limit.* B1 says 25 full sequences fit. Batch 32 and 48 log
   `preempted_seqs` = 7 and 23, which is exactly batch − 25. `kv_cache_util` pins at 0.97, which is 25 sequences.
2. *The resident batch is capped at 25.* `itl_ms_p50` is flat from batch 32 to 48 (101.79 → 100.0) despite 50% more
   requests. If all 48 were resident they would need 22.6 GB of KV, which exceeds the 12.08 GB pool.
3. *Decode is memory-bandwidth-bound.* Bytes read per decode step = weights (8.4 GB) + resident sequences × average
   context × 114,688 B. Dividing by `itl_ms_p50` gives an effective **191–200 GB/s on every one of the 13 rows**,
   about 65% of the 300 GB/s peak (`results/B2_bandwidth_model.csv`). This model also explains why scaling is already
   sub-linear *before* the cliff. At 3840 average context, each extra sequence adds 0.44 GB per step (≈2.2 ms), so
   per-request ITL grows from 51 ms (batch 4) to 96 ms (batch 24).
4. *Preempted sequences run as a second wave.* Without preemption, wall ≈ N × TTFT_p50 + (gen−1) × ITL_p50 fits all
   11 non-preempted rows within ±5% (batch 24: 61.10 vs 61.16 s). This is consistent with prefills being serialised.
   It breaks only on the preempted rows: 72.4 vs 94.71 s, and 97.0 vs 151.41 s. A **two-wave model** (25 sequences,
   then the rest, with wall times interpolated from the measured unsaturated rows) predicts **97.0 s for batch 32
   (measured 94.71, −2.4%)**. For batch 48 it predicts only 122.3 s against 151.41 measured. That leaves **≈29 s (19%)
   unexplained**. My hypothesis is repeated preempt/recompute cycles (thrashing): vLLM's default preemption discards
   a victim's KV and re-prefills it later. B4 is designed to test this. It is **unverified** from the log alone,
   because `preempted_seqs` counts sequences preempted *at least once*, not preemption events.

**One change: cap concurrency at KV capacity for the long-context pool, `max_num_seqs=24`.**
I chose 24 (not 25) because 24 is a measured row with 0 preemptions.
- *Predicted effect* (anchored on measured rows, not a model): a 48-request burst runs as two clean waves of 24,
  giving wall ≈ 2 × 61.16 = **122.3 s (vs 151.41)**, generated goodput **200.9 tok/s (vs 162.3, +23.8%)**,
  `preempted_seqs` **0 (vs 23)**, peak `kv_cache_util` 0.93.
- *Honest trade-offs:* for a 32-request burst the prediction is 61.16 + 36.30 = 97.5 s against 94.71 measured, so
  **no gain (≈ −3%)**. Requests in the second wave queue for about 61 s, so for a 48-burst the p95 request finishes
  near 122 s after submission, while the slowest request improves from ≈151 to ≈122 s (= `wall_clock_s`). I don't
  compare this with the logged `e2e_ms_p95` (105.4 s), because that column exceeds wall-clock time on 12/13 rows and
  is not measured on the same clock (see the end of this file). Whether p95 latency gets worse must be measured in
  the validation rerun.
- *Validation:* rerun rows 13–14 with `--max-num-seqs 24`. The prediction is confirmed if `preempted_seqs`=0, the
  batch-48 wall is 122 ± 6 s and goodput is ≥190 tok/s.
- *The bigger lever, not proposed as "the" change because its estimate rests on my model rather than a measured row:*
  an fp8 KV cache halves bytes/token to 57,344, so 51 sequences fit. The bandwidth + serial-prefill model then
  predicts ≈74 s and ≈333 tok/s for batch 48 (ITL ≈ 97 ms at 195 GB/s; 48 × 0.5 s prefill + 511 × 97 ms decode). That needs a quality evaluation of fp8 KV first.

## B3 — The misread column and honest goodput

**The misread column is `reported_tok_s`.** For all 13 rows,
`reported_tok_s = (prompt_len + gen_len) × num_requests / wall_clock_s` within 0.03%
(`results/B3_table.csv`). It counts **prompt tokens as throughput**. In the long rows, 3584/4096 = **87.5%** of
the "throughput" is prompt tokens that were read, not generated.

**Honest goodput for row 12 (batch 24, prompt 3584, gen 512, 24 requests, 61.16 s, 1607.4 tok/s):**
- Method A, wall clock: 24 × 512 / 61.16 s = **200.9 generated tok/s**.
- Method B, counter: 1607.4 × 512 / (3584 + 512) = **200.9 tok/s**. The two methods agree to 0.005%.
- Cross-check C, latency columns only: wall ≈ 24 × 0.5005 + 511 × 0.09607 = 61.10 s, which gives 201.1 tok/s.
  The decode-phase-only rate 24 / 0.09607 s = 249.8 tok/s is an upper bound, because it ignores prefill time.
- In requests: 24 / 61.16 = 0.39 req/s per L4.

**Why both v0 conclusions fail:**
1. *"Longer prompts give better throughput"* (batch 16: 1311 vs 883). In generated tokens: long 163.9 vs short
   294.5 tok/s. Long prompts deliver **44% fewer** useful tokens per second, and 0.32 vs 1.15 req/s. The 1311 figure
   is mostly prompt tokens.
2. *"Batch 48 → ~3200 tok/s"* (linear from 1600). The log already contains batch 48: **1298.5 reported and 162.3
   generated tok/s**. Linear scaling is impossible past 25 resident sequences (B1). The "best observed 1600" is also
   wrong on its own terms: the best reported figure is 2267.3 (short prompts, batch 64).

**What the report should have said:** "For 3584-in/512-out requests one L4 delivers about 200 generated tok/s
(0.39 req/s) at 24 concurrent requests. Above 25 concurrent 4096-token sequences the KV cache is full, the scheduler
preempts, and goodput *falls* (162 tok/s at batch 48). Plan long-context capacity at ≤24 concurrent requests and
about 0.39 req/s per GPU. Short 512/256 requests reach 756 generated tok/s at batch 64 and had not saturated."

## B4 — Confirmatory counter

Pull vLLM's preemption counter, **`vllm:num_preemptions`** (Prometheus counter, scraped as
`vllm:num_preemptions_total`; I checked the name in `vllm/v1/metrics/loggers.py` on vLLM main). It counts
preemption *events*, whereas the log's `preempted_seqs` counts sequences.
- Expected: Δ = 0 for every row with batch ≤ 24, ≥ 7 for batch 32, and ≥ 23 for batch 48. It should be 0 after the
  `max_num_seqs=24` change.
- **The discriminating value:** if the batch-32 Δ ≈ 7 (one preemption per victim, matching the clean two-wave fit)
  and the batch-48 Δ is **well above 23**, repeated preemption explains the unexplained 29 s. If the batch-48 Δ is
  exactly 23, my thrashing hypothesis is wrong, and the extra time must come from elsewhere, for example the cost
  of recomputing prefill. Read it alongside `vllm:kv_cache_usage_perc` (expect a plateau at ≈0.97) and
  `vllm:num_requests_waiting` (> 0 during the run).

## Things in the log I could not reconcile (not used for any conclusion)

- `e2e_ms_p95` exceeds `wall_clock_s` on 12 of 13 rows; only batch-48 long is below (batch 1: 12.86 s vs 10.94 s). That is impossible if both
  are measured from the same simultaneous submission. The two are probably measured at different points (client
  vs server). I don't use `e2e_ms_p95` quantitatively.
- `ttft_ms_p50` is flat at about 500 ms from batch 4 to 24, while the total prefill work grows 6×. Prefilling
  3584 tokens is 2 × 4.2e9 × 3584 ≈ 30 TFLOP, about 0.25 s at the 121 TFLOPS peak, so 500 ms is about one prompt at
  50% MFU. This suggests the harness measures TTFT from when a request is *scheduled*, not from submission.
  The serial-prefill fit in B2 is consistent with that, but I treat it as an observation, not a proven mechanism.
