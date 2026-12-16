# Decision memo: casual register in hi / kn / ta / te / bn / mr

**Recommendation: (c) prompt-engineering, gated per language, with a pre-committed fallback to (a) LoRA-SFT only for
whichever of Hindi / Kannada misses the day-5 gate.** There is no six-language SFT. What binds is not the GPU but
that **we can verify quality in only 2 of 6 languages, with 30 reviewer-hours.**

### Assumptions (F = given, E = estimate)
- F: 1× A100-80GB for 2 weeks (336 GPU-h); hi+kn reviewer, 10 h/week × 3 = **30 h**; no API budget.
- E: the main model is FLM-4B (4.2B); a reply is ≈120 English-token-equivalents; a blind pairwise judgment takes
  1.5 min (40/h), which day 1 measures.
- F (Part A, 128k tokenizer): the same content costs hi 2.5×, mr 2.8×, bn 5.8×, ta 7.6×, te 8.3×, kn 8.9× English
  tokens.
- Inference: with no API, (a)'s casual targets must come from a **local model prompted to be casual**, then filtered.
  So (a) is bounded by that model's best outputs and by our ability to filter them, which needs a reviewer.

### Back-of-envelope arithmetic (reproduced and tested: `partC/arithmetic.py`, `partC/test_partC.py`)

| | (a) SFT, synthetic pairs | (b) ≤1B rewriter | (c) prompt only |
|---|---|---|---|
| data | tokens = 2k pairs/lang × 600 eng-eq × parity. *Six languages (rejected):* 12k pairs, 43.1M tokens, ≈10 GPU-h to generate at 1.2k tok/s (E). *Fallback, hi + kn:* 4k pairs, **13.7M tokens**, 3.2 GPU-h. With best-of-n at a 20% yield: **41.0M generated, 9.5 GPU-h** | needs the same pairs | none |
| GPU | 6·N·D at 40% MFU: six languages 2.4 GPU-h/epoch; **fallback hi + kn: 0.77 GPU-h/epoch** (kn only 0.60). Not binding. | small | day-1 sweep: 0.86M tokens ≈ **0.2 GPU-h** |
| serving | 0 | 1B fp16: 2 GB ÷ 195 GB/s (Part B) ≈ 10 ms/token. kn reply ≈1,070 tokens → **+11 s**; hi +3 s. Unstreamable. | English instructions ≈150 tokens. Two kn few-shot examples cost ≈710 tokens.  |
| review | data defect rate to ±5 pp: 770 pairs = **19.2 h (64%)**; ta/te/bn/mr: **0%** | as (a), plus meaning drift on every rewrite | final outputs only |

**Reviewer budget: 1,200 judgments.** The base plan uses 800 (day 1: 100; day-5 gate: 200; week-2 iteration: 100;
week-3 final: 400, ±6.4 pp per language) plus 5 h of rubric work = 25 h. Each language in SFT fallback adds 100
judge-calibration labels: one language = 27.5 h, **both = 30.0 h, zero slack**. A full SFT data audit (19.2 h) never
fits, so (a) cannot be primary. (b) needs (a)'s data *and* adds 3–11 s of unstreamable latency.

**Hi + kn sign-off says nothing about ta/te/bn/mr.** For those languages only "no harm" is measurable
(language/script ID, length, refusals), not casualness. They stay on the formal baseline at launch unless a native
reviewer is found.

### Success metric (per-language launch gate)
- **hi, kn** (200 held-out prompts, blind pairs vs current output): **casual-preferred win rate ≥ 70%** (95% lower
  bound ≥ 63.6%), **meaning or factual errors ≤ 3%**, instruction-following failures ≤ baseline + 2 pp.
- **All six (automated)**: ≥ 98% of replies in the correct language and script; median tokens within ±25% of baseline.

### Kill criterion and decision procedure (hi and kn separately)
**Day-5 gate** (n = 100 per language, ±9.8 pp):

- **KILL**: win < 55% or meaning errors > 5%. Drop prompt-only and start SFT for **that language only**.
- **PASS**: win ≥ 70% and meaning errors ≤ 3%. Freeze the prompt.
- **GRAY**: anything in between. In week 2, keep iterating the prompt *and* train that language's SFT (≤ 7.4 GPU-h to
  generate, 0.6 GPU-h/epoch). Then run 50 blind SFT-vs-prompt pairs; the winner goes forward, a tie goes to the prompt.

Fallback SFT uses best-of-n generations from the best prompt, filtered by a judge calibrated on 100 reviewer labels.
If fewer than 20% of a language's day-1 samples are acceptable, (a) is dead too: escalate for new resources.

**Week-3 final gate** (n = 200): **ship casual only at win ≥ 70% and meaning errors ≤ 3%.** There is no gray zone at
launch: anything below the bar launches on the formal baseline.

### Day-1 experiment
Generate replies to 50 representative prompts per language with FLM-4B under four prompts: (0) current; (1) English
casual-style instructions; (2) (1) plus two in-language examples; (3) a persona. Score all six languages
automatically. The reviewer blind-rates 50 hi + 50 kn pairs (best variant vs baseline, 2.5 h). **Outputs:** win and
meaning-error rates (±13 pp), the share of acceptable samples ((a)'s data yield), and minutes per pair. **This can
change the decision:** it gives an early PASS / GRAY / KILL read, and a yield below 20% rules out (a).
