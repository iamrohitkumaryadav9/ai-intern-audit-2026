# Decision memo: casual register in hi / kn / ta / te / bn / mr

**Recommendation: (c) prompt-engineering, gated per language, with a pre-committed fallback to (a) LoRA-SFT for
Hindi + Kannada only.** The GPU is not what binds. What binds is that **we can verify quality in only 2 of 6
languages, with 30 reviewer-hours.**

### Assumptions (F = given, E = estimate)
- F: 1× A100-80GB for 2 weeks (336 GPU-h); hi+kn reviewer, 10 h/week × 3 = **30 h**; no API budget.
- E: the main model is FLM-4B (4.2B); a reply is ≈120 English-token-equivalents; a blind pairwise judgment takes
  1.5 min (40/h). Day 1 measures that.
- F (Part A, 128k tokenizer): the same content costs hi 2.5×, mr 2.8×, bn 5.8×, ta 7.6×, te 8.3×, kn 8.9× English
  tokens.
- Inference: with no API, "casual" targets for (a) must come from a **local model prompted to be casual**, and then
  be filtered. So (a) is bounded by that generator's best outputs *and* by our ability to filter them. Filtering in
  kn needs the reviewer; in ta/te/bn/mr nobody can do it.

### Back-of-envelope arithmetic (reproduced by `python partC/arithmetic.py`)

| | (a) SFT, synthetic pairs | (b) ≤1B rewriter | (c) prompt only |
|---|---|---|---|
| data | 12k pairs (2k × 6) × ≈3.6k tokens (mean parity ≈6) = **43M tokens**; ≈10 GPU-h at 1.2k tok/s (E) | needs the same pairs | none |
| GPU | 6·N·D = 6 × 4.2e9 × 43M = 1.1e18 FLOP → **2.4 GPU-h/epoch** at 40% MFU. Not binding. | small | ≈2 GPU-h per eval sweep |
| serving | 0 | 1B fp16: 2 GB / 195 GB/s (Part B) ≈ 10 ms/token. kn reply ≈1,070 tokens → **+11 s**, hi +3 s. Unstreamable. | English instructions ≈150 tokens. Two kn few-shot examples cost ≈710 tokens (parity×), so use them only if they earn it. Prefix caching amortises the cost. |
| review | data defect rate to ±5 pp: 385 pairs/lang × 2 = **19.2 h (64% of budget)**; ta/te/bn/mr: **0%** | same as (a), plus meaning drift on every rewrite | final outputs only |

**Reviewer budget: 30 h × 40 = 1,200 judgments.** The plan uses 800 = 20 h: 100 on day 1–2, 300 for iteration,
and 400 for the week-3 final (200/lang → ±6.4 pp at p = 0.7). Another 5 h goes to the rubric and 5 h is slack.
**Nothing is left to audit SFT data**, which is why (a) loses. (b) loses because it needs (a)'s data *and* adds
3–11 s of unstreamable latency.

**Hi + kn sign-off says nothing about ta/te/bn/mr.** For those languages I can only measure "no harm"
automatically: language/script ID, length and refusals. I can't measure casualness. They stay on the formal
baseline at launch unless a native reviewer is found. Formal and correct beats casual and broken.

### Success metric (per-language launch gate)
- **hi and kn**: 200 held-out prompts, blind pairs vs the current output. **Casual-preferred win rate ≥ 70%**
  (lower 95% bound > 60%), **meaning or factual errors introduced ≤ 3%**, and instruction-following failures
  ≤ baseline + 2 pp.
- **All six (automated)**: ≥ 98% of replies in the correct language and script; median reply tokens within ±25% of
  baseline, so cost does not drift.

### Kill criterion
**By end of day 5**, if the best prompt variant scores **< 55% casual win rate in Kannada** (n = 100), or introduces
meaning errors in **> 5%** of pairs, prompt-only is dropped for that language. Week-2 GPU time then goes to
**LoRA-SFT on hi + kn**, using best-of-n generations from the best prompt, filtered by an automatic judge calibrated
against ≈100 reviewer labels. If no prompt variant produces *any* reviewer-accepted casual Kannada in ≥ 20% of
samples, there is nothing to filter, so (a) is not viable either. Escalate: "casual Kannada needs new resources".

### Day-1 experiment
50 representative prompts each in hi and kn (and 50 per other language, scored automatically only). Generate with
FLM-4B on the A100 under four prompts:
- (0) the current prompt;
- (1) English casual-style instructions;
- (2) (1) plus two in-language casual examples;
- (3) a persona prompt.

Run the automated metrics on all six languages. The reviewer then spends 2.5 h blind-rating 50 hi + 50 kn pairs
(best automated variant vs baseline) and times themselves. **Outputs:** win rate and meaning-error rate per
language (±13 pp at n = 50), the share of individually acceptable casual samples (this is (a)'s data yield),
measured minutes per pair, and the token cost of variant (2). **This can change the decision:** ≥ 70% in both
languages confirms (c); < 55% in kn starts the kill path; a near-zero acceptable-sample yield also rules out (a).
