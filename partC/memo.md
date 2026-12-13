# Decision memo: casual register in hi / kn / ta / te / bn / mr

**Recommendation: (c) prompt-engineering, gated per language, with a pre-committed fallback to (a) LoRA-SFT for
Hindi and Kannada only.** The constraint that binds is not the GPU. It is that **we can verify quality in 2 of the 6
languages**, with 30 reviewer-hours.

### Assumptions (E = estimate, F = fact from the brief)
- F: 1× A100-80GB for 2 weeks (336 GPU-h); reviewer for hi+kn, 10 h/week × 3 weeks = **30 h**; no API budget.
- E: the main model is FLM-4B (4.2B). Replies average ≈120 English-token-equivalents of content.
- E: blind pairwise review (casual? meaning kept?) takes ≈1.5 min per pair, so 40 pairs/h. Day 1 measures this.
- F (Part A): with a 128k-vocab tokenizer the same content costs hi 2.5×, kn 8.9×, ta 7.6×, te 8.3×, bn 5.8×, mr 2.8×
  English tokens.
- Key inference: with no API, synthetic "casual" targets must come from a **local** model, prompted to be casual.
  So (a) can be at most as good as the best prompt-engineered output of that generator. (a) is (c) plus
  distillation.

### Back-of-envelope arithmetic
All of these numbers are reproduced by `python partC/arithmetic.py`.
| | (a) SFT on synthetic pairs | (b) ≤1B rewriter | (c) prompt only |
|---|---|---|---|
| data | 2,000 pairs × 6 langs = 12k pairs. ≈3.6k tokens/pair at mean parity ≈6 → **≈43M tokens generated**. At ~1.2k tok/s batched on the A100 that is ≈10 GPU-h (E) | same pair data needed to train it | none |
| GPU | LoRA, 6·N·D = 6 × 4.2e9 × 43M ≈ 1.1e18 FLOP. At 40% of 312 TFLOPS ≈ **2.4 GPU-h/epoch**. GPU is not binding. | small | eval generation only (≈2 GPU-h per sweep) |
| serving | 0 | +1 model per reply, unstreamable. 1B fp16 ≈ 2 GB read/token ÷ ~195 GB/s ≈ 10 ms/token (Part B bandwidth). kn reply ≈1,070 tokens → **≈+11 s**; hi ≈300 → +3 s | system prompt in English ≈150 tokens (parity 1×). In-language few-shot costs parity×: 2 kn examples (≈40 English-token-equivalents each) ≈ 710 tokens, so examples only if they earn it. Prefix caching amortises them. |
| review | estimating the hi+kn data defect rate to ±5 pp needs 385 pairs/lang = 770 pairs = **19.2 h (64% of the budget)**, with **0% coverage of ta/te/bn/mr** | same as (a), plus meaning-drift checks on every rewrite | only final outputs need review |
| risk | weight change across 6 languages, 4 of them unreadable by us; possible factuality regressions | meaning drift; a 1B model's casual kn/te quality is unknown | weak instruction-following at 4B in Dravidian languages |

**Reviewer budget: 30 h × 40 = 1,200 judgments.** Plan: 100 on day 1–2, 300 for week-1 iteration, and 400 for the
week-3 final (200 hi + 200 kn, which gives a 95% CI of ±6.4 pp at p = 0.7). That uses 20 h, plus 5 h for the rubric
and calibration and 5 h of slack. There is **no budget left to audit SFT training data**, which is the main reason
(a) loses. (b) loses because it needs (a)'s data *and* adds about 3–11 s of unstreamable latency per reply.

**Hi + kn sign-off does not validate ta/te/bn/mr.** For those four languages, I can measure "no harm" automatically:
script/language-ID correctness, length, and refusals. I can't measure casualness. My recommendation is to keep them
on the formal baseline at launch unless a native reviewer is found. Formal and correct beats casual and broken.

### Success metric (launch gate, per language)
For hi and kn, on 200 held-out prompts, the reviewer judges blind pairs against the current output:
- **casual-preferred win rate ≥ 70%**, with the lower 95% bound > 60%;
- **meaning or factual errors introduced ≤ 3%** of pairs;
- instruction-following failures no worse than baseline + 2 pp.

For all six languages (automated): ≥ 98% of replies in the correct language and script, and median reply tokens
within ±25% of baseline, so cost doesn't drift (Part A).

### Kill criterion
**By end of day 5:** if the best prompt variant gets **< 55% casual win rate in Kannada** (n = 100), or introduces
meaning errors in **> 5%** of pairs, prompt-only is abandoned for that language. Week-2 GPU time then goes to
**LoRA-SFT on hi + kn only**, with data generated from the best day-1 prompt and filtered with the reviewer's
calibrated rubric. If *no* local generator reaches 55% in Kannada, (a) is dead too, because the data can't be
better than its generator. In that case we escalate to leadership: "casual Kannada is not achievable in 3 weeks
without new resources".

### Day-1 experiment
Take 50 representative prompts each in hi and kn (plus 50 per other language, scored automatically only). Generate
with FLM-4B on the A100 under: (0) the current prompt; (1) English casual-style instructions; (2) (1) plus two
in-language casual examples; (3) a persona prompt. Run the automated metrics on all six languages. The reviewer then
spends 2.5 h blind-rating 50 hi + 50 kn pairs (best automated variant vs baseline) and times themselves.
**Outputs:** win rate per variant (±13 pp at n = 50), meaning-error rate, measured reviewer minutes per pair, and
the token cost of variant (2).
**This can change the decision:** ≥ 70% in both languages confirms (c). < 55% in kn triggers the kill path above
and tells us whether (a)'s data can be generated at all.
