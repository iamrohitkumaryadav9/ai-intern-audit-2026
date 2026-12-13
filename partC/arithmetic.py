#!/usr/bin/env python3
"""Back-of-envelope arithmetic behind partC/memo.md. Every input is an explicit
assumption (E) or a fact from the brief / Parts A-B (F); change one and rerun.

    python partC/arithmetic.py
"""
import math

# ---- inputs ----
PARITY = {"hin": 2.52, "mar": 2.80, "ben": 5.76, "kan": 8.86, "tam": 7.65, "tel": 8.29}  # F: Part A, llama3-128k analog
PAIRS_PER_LANG = 2000            # E
SRC_ENG_EQ, CASUAL_ENG_EQ = 300, 300   # E: formal source reply + casual rewrite, English-token equivalents
GEN_TOK_S = 1200                 # E: batched generation throughput on the A100
MAIN_PARAMS = 4.2e9              # F: FLM-4B
A100_TFLOPS, MFU = 312e12, 0.40  # F peak bf16 dense; E utilisation
REPLY_ENG_EQ = 120               # E
REWRITER_BYTES_PER_TOKEN = 2e9   # E: 1B params fp16, weights read once per decode step
EFF_BW = 195e9                   # F: effective bandwidth fitted in Part B (L4)
FEWSHOT_ENG_EQ = 2 * 40          # E: two short in-language examples
REVIEW_MIN_PER_PAIR = 1.5        # E (measured on day 1)
REVIEW_HOURS = 10 * 3            # F
RUBRIC_HOURS = 5                 # E
EVAL_PROMPTS, EVAL_VARIANTS = 50, 4  # day-1 sweep: 50 prompts x 4 prompt variants x 6 languages

# ---- gate thresholds (memo "Success metric" / "Kill criterion") ----
WIN_SHIP, WIN_KILL = 0.70, 0.55
ERR_SHIP, ERR_KILL = 0.03, 0.05


def ci_halfwidth(p, n):
    return 1.96 * math.sqrt(p * (1 - p) / n)


def sft_scenario(langs, yield_=1.0, pairs_per_lang=PAIRS_PER_LANG):
    """Tokens and GPU-hours for an SFT run over `langs`.

    yield_ = fraction of generated casual candidates that survive filtering. To keep
    `pairs_per_lang` accepted pairs, 1/yield_ casual candidates are generated per pair
    (expected value); the formal source reply is generated once per pair.
    Training uses only the accepted pairs."""
    gen = sum(pairs_per_lang * PARITY[l] * (SRC_ENG_EQ + CASUAL_ENG_EQ / yield_) for l in langs)
    train = sum(pairs_per_lang * PARITY[l] * (SRC_ENG_EQ + CASUAL_ENG_EQ) for l in langs)
    return {
        "langs": list(langs), "yield": yield_, "pairs": pairs_per_lang * len(langs),
        "gen_tokens": gen, "gen_gpu_h": gen / GEN_TOK_S / 3600,
        "train_tokens": train, "train_flop": 6 * MAIN_PARAMS * train,
        "train_gpu_h_per_epoch": 6 * MAIN_PARAMS * train / (A100_TFLOPS * MFU) / 3600,
    }


def gate(win_rate, meaning_err, stage):
    """Decision procedure for one language.

    stage="day5" (n=100): KILL / PASS / GRAY.  stage="final" (n=200): SHIP / NO_SHIP.
    GRAY = neither killed nor passed (55% <= win < 70%, or meaning error in (3%, 5%]).
    At the final gate there is no gray zone: anything short of the ship bar launches
    on the formal baseline."""
    if stage == "final":
        return "SHIP" if (win_rate >= WIN_SHIP and meaning_err <= ERR_SHIP) else "NO_SHIP"
    if win_rate < WIN_KILL or meaning_err > ERR_KILL:
        return "KILL"
    if win_rate >= WIN_SHIP and meaning_err <= ERR_SHIP:
        return "PASS"
    return "GRAY"


def reviewer_ledger(n_langs_needing_sft):
    """Judgments used (1.5 min each) for hi+kn, given how many of the two languages
    end the day-5 gate in KILL or GRAY (each needs judge calibration + head-to-head)."""
    items = {
        "day1 (50 hi + 50 kn)": 100,
        "day5 gate (100 hi + 100 kn)": 200,
        "week2 prompt iteration": 100,
        "week3 final gate (200 hi + 200 kn)": 400,
        "SFT judge calibration (100/lang)": 100 * n_langs_needing_sft,
        "SFT-vs-prompt head-to-head (50/lang)": 50 * n_langs_needing_sft,
    }
    # head-to-head is funded by giving up the same number of week-2 prompt-iteration judgments
    items["week2 prompt iteration"] -= items["SFT-vs-prompt head-to-head (50/lang)"]
    judgments = sum(items.values())
    hours = judgments * REVIEW_MIN_PER_PAIR / 60 + RUBRIC_HOURS
    return items, judgments, hours


def main():
    mean_parity = sum(PARITY.values()) / len(PARITY)
    print(f"mean parity over 6 langs = {mean_parity:.2f}")

    print("\n(a) SFT scenarios (tokens use per-language parity; yield = accepted fraction of casual candidates)")
    for name, langs, y in (("full six, no filtering", PARITY, 1.0),
                           ("fallback hi+kn, no filtering", ("hin", "kan"), 1.0),
                           ("fallback hi+kn, yield 20%", ("hin", "kan"), 0.2),
                           ("fallback kn only, yield 20%", ("kan",), 0.2),
                           ("full six, yield 20% (reference)", PARITY, 0.2)):
        s = sft_scenario(langs, y)
        print(f"  {name:<34} pairs={s['pairs']:>6,}  generated={s['gen_tokens'] / 1e6:6.2f}M tok = {s['gen_gpu_h']:5.2f} GPU-h"
              f"  | train={s['train_tokens'] / 1e6:6.2f}M tok, 6ND={s['train_flop']:.2e} -> {s['train_gpu_h_per_epoch']:.2f} GPU-h/epoch")

    n_audit = math.ceil(1.96 ** 2 * 0.25 / 0.05 ** 2)
    print(f"\n(a) audit to +/-5pp: {n_audit} pairs/lang x 2 = {2 * n_audit} pairs = {2 * n_audit * REVIEW_MIN_PER_PAIR / 60:.1f} h "
          f"({100 * 2 * n_audit * REVIEW_MIN_PER_PAIR / 60 / REVIEW_HOURS:.0f}% of reviewer budget); ta/te/bn/mr coverage 0%")
    ms_tok = REWRITER_BYTES_PER_TOKEN / EFF_BW * 1e3
    for l in ("hin", "kan"):
        t = REPLY_ENG_EQ * PARITY[l]
        print(f"(b) {l}: reply ~{t:.0f} tokens x {ms_tok:.1f} ms = +{t * ms_tok / 1e3:.1f} s per reply (unstreamable)")
    print(f"(c) two kn few-shot examples = {FEWSHOT_ENG_EQ * PARITY['kan']:.0f} tokens (vs {FEWSHOT_ENG_EQ} in English)")
    sweep = EVAL_PROMPTS * EVAL_VARIANTS * REPLY_ENG_EQ * sum(PARITY.values())
    print(f"(c) day-1 eval sweep: {EVAL_PROMPTS}x{EVAL_VARIANTS}x6 replies = {sweep / 1e6:.2f}M tokens = {sweep / GEN_TOK_S / 3600:.2f} GPU-h")

    print(f"\nreview capacity = {REVIEW_HOURS * 60 / REVIEW_MIN_PER_PAIR:.0f} judgments ({REVIEW_HOURS} h)")
    for k in (0, 1, 2):
        items, j, h = reviewer_ledger(k)
        print(f"  ledger, {k} language(s) needing SFT: {j} judgments + {RUBRIC_HOURS} h rubric = {h:.1f} h "
              f"(slack {REVIEW_HOURS - h:.1f} h)")
    for n, p in ((50, 0.7), (100, 0.5), (100, 0.55), (200, 0.7)):
        print(f"95% CI half-width n={n}, p={p}: +/-{100 * ci_halfwidth(p, n):.1f} pp")
    print(f"final gate: p_hat=0.70, n=200 -> lower 95% bound {100 * (0.70 - ci_halfwidth(0.70, 200)):.1f}%")


if __name__ == "__main__":
    main()
