# AI usage

I used **Claude Code (Claude Opus 5.5) as an agent**. It wrote essentially all of the code, ran the experiments and
drafted every document, including NOTEBOOK.md. I directed it through a detailed brief and follow-up reviews.

## How the work was split

**My direction**
- **Evaluation requirements.** The brief I gave the agent required, for every claimed flaw, a hypothesis, an isolated
  experiment, before/after numbers and remaining uncertainty. It also required a regression test per confirmed
  defect, at least two tokenizers and denominators, and a cross-check of important arithmetic.
- **Reporting rules.** No invented bugs, results or dead ends; failed hypotheses stay in the notebook; anything
  untested is marked unverified.
- **Review of Part C.** I found two flaws in the memo. It priced a six-language SFT while recommending a two-language
  fallback, and it had no rule for results between the 55% kill and 70% ship thresholds. Both are fixed.
- **Final checks I asked for.** A consistency sweep of the whole submission, a clean rebuild, and a check of the
  archive contents. I also ruled out claiming any native-speaker validation.

**The agent's work**
- All scripts and tests, and the corpus build from FLORES-200.
- The specific technical choices within that brief: parity as the decision metric, the tokenizer set,
  `max_num_seqs=24`, and prompt-first for Part C.
- The Hindi glosses in `partA/experiments/sample_alignment.tsv`. **No native speaker has checked them.** The main
  evidence that the samples aren't parallel is the named-entity check, which doesn't depend on the glosses.

In NOTEBOOK.md, "I" is the agent, except where E8 credits my review of Part C.

## Where the AI misled, and how it was caught

1. **Wrong fact from memory.** It assumed vLLM's default KV block size is 16; the vLLM source says 64. No result changed.
2. **A bug that looked like a finding.** Its first Part B script applied the 4096-token capacity (25) to 768-token
   sequences, which created false mismatches with the log.
3. **Overstated replication.** It wrote that the dev split agreed "within 0.03 in almost every cell". Only 32 of 42
   cells did. The claim is now "within 2.6% relative".
4. **An invented notebook line.** It wrote that its "first instinct was SFT" for Part C, which wasn't true. It removed
   the line before committing.
5. **Part C didn't match its own recommendation.** These are the two flaws I found, above. The follow-up sweep then
   found more, including an evaluation-cost estimate that was 10× too high and a reviewer plan that exceeded its own
   budget.

Details are in NOTEBOOK.md (E5, E6, E8).

## What was checked, and what wasn't

- The agent reproduced v0's exact output before changing anything, and the ablation harness is asserted equal to the
  original code.
- 38 tests pass, and a clean rebuild reproduces the committed result files exactly. The agent ran both.
- These checks were run by the agent. This file does not claim that I re-derived every result by hand.
- Not verified: the served model's own tokenizer, the cause of the unexplained 29 s at batch 48, and the Part C
  estimates for review speed and generation throughput.
