#!/usr/bin/env python3
"""Back-of-envelope arithmetic behind partC/memo.md. Every input is an explicit
assumption (E) or a fact from the brief / Parts A-B (F); change one and rerun.

    python partC/arithmetic.py
"""
import math

# ---- inputs ----
PARITY = {"hin": 2.52, "mar": 2.80, "ben": 5.76, "kan": 8.86, "tam": 7.65, "tel": 8.29}  # F: Part A, llama3-128k analog
PAIRS_PER_LANG = 2000            # E
PAIR_ENG_EQ_TOKENS = 300 + 300   # E: source reply + casual rewrite, English-token equivalents
GEN_TOK_S = 1200                 # E: batched generation throughput on the A100
MAIN_PARAMS = 4.2e9              # F: FLM-4B
A100_TFLOPS, MFU = 312e12, 0.40  # F peak bf16 dense; E utilisation
REPLY_ENG_EQ = 120               # E
REWRITER_BYTES_PER_TOKEN = 2e9   # E: 1B params fp16, weights read once per decode step
EFF_BW = 195e9                   # F: effective bandwidth fitted in Part B (L4)
FEWSHOT_ENG_EQ = 2 * 40          # E: two short in-language examples
REVIEW_MIN_PER_PAIR = 1.5        # E (measured on day 1)
REVIEW_HOURS = 10 * 3            # F


def ci_halfwidth(p, n):
    return 1.96 * math.sqrt(p * (1 - p) / n)


def main():
    mean_parity = sum(PARITY.values()) / len(PARITY)
    n_pairs = PAIRS_PER_LANG * len(PARITY)
    gen_tokens = n_pairs * PAIR_ENG_EQ_TOKENS * round(mean_parity)
    print(f"mean parity over 6 langs = {mean_parity:.2f} (rounded to {round(mean_parity)})")
    print(f"(a) pairs = {n_pairs:,}; tokens generated = {gen_tokens / 1e6:.1f}M; generation = {gen_tokens / GEN_TOK_S / 3600:.1f} GPU-h")
    flops = 6 * MAIN_PARAMS * gen_tokens
    print(f"(a) SFT 6ND = {flops:.2e} FLOP -> {flops / (A100_TFLOPS * MFU) / 3600:.2f} GPU-h per epoch")
    n_audit = math.ceil(1.96 ** 2 * 0.25 / 0.05 ** 2)
    print(f"(a) audit to +/-5pp: {n_audit} pairs/lang x 2 = {2 * n_audit} pairs = {2 * n_audit * REVIEW_MIN_PER_PAIR / 60:.1f} h "
          f"({100 * 2 * n_audit * REVIEW_MIN_PER_PAIR / 60 / REVIEW_HOURS:.0f}% of reviewer budget); ta/te/bn/mr coverage 0%")
    ms_tok = REWRITER_BYTES_PER_TOKEN / EFF_BW * 1e3
    for l in ("hin", "kan"):
        t = REPLY_ENG_EQ * PARITY[l]
        print(f"(b) {l}: reply ~{t:.0f} tokens x {ms_tok:.1f} ms = +{t * ms_tok / 1e3:.1f} s per reply (unstreamable)")
    print(f"(c) two kn few-shot examples = {FEWSHOT_ENG_EQ * PARITY['kan']:.0f} tokens (vs {FEWSHOT_ENG_EQ} in English)")
    judgments = REVIEW_HOURS * 60 / REVIEW_MIN_PER_PAIR
    print(f"review capacity = {judgments:.0f} judgments; plan 100+300+400 = 800 -> {800 * REVIEW_MIN_PER_PAIR / 60:.0f} h")
    for n, p in ((50, 0.7), (100, 0.5), (200, 0.7)):
        print(f"95% CI half-width n={n}, p={p}: +/-{100 * ci_halfwidth(p, n):.1f} pp")


if __name__ == "__main__":
    main()
