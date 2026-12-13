# AI usage

## What the AI did

This submission was produced with **Claude Code (Claude Opus 5.5) running as an agent** in my repository. It
received a detailed task prompt I wrote. **The agent wrote essentially all of the code and the first drafts of
every document** and ran every experiment: corpus build, ablations, tokenizer analysis, Part B script, tests. It
also kept NOTEBOOK.md as it worked. I'm stating that plainly, because what matters here is which parts I understand
and have checked.

| area | AI role |
|---|---|
| `build_corpus.py`, `tokaudit.py`, `analyze.py`, `fertility_v1.py`, the experiments, the tests | written by the agent |
| `partB/analysis.py`, `partC/arithmetic.py` | written by the agent |
| README / corrected_analysis / memos / calculations / DEFENSE | drafted by the agent |
| Hindi glosses in `partA/experiments/sample_alignment.tsv` | the agent's translation. **Needs a native-speaker check** (I can do Hindi) |

## Where the AI was wrong, and how it was caught

All of these are recorded in NOTEBOOK.md (E5, E6), where they happened:

1. **Hallucination-in-waiting:** it assumed vLLM's default KV block size is 16. Reading vLLM's source showed 64. No
   result changed, because all lengths are multiples of 64, but the wrong value would have gone into the write-up.
2. **A bug that looked like a finding:** its first Part B script applied the 4096-token capacity (25) to 768-token
   sequences. That produced fake "mismatches" with the log on short-prompt rows. Fixed by computing capacity per row.
3. **Overstated replication:** it wrote "dev replicates within 0.03 in almost every cell". That was true for only
   32/42 cells. Corrected to "within 2.6% relative".
4. **Arithmetic slips caught by recomputing from the result files:** "2% audit = 480 pairs" (actually 80; replaced
   with a meaningful 770-pair figure); "11/13 rows" (12/13); "917.5 MiB" (896 MiB); "+3.4%" (+3.5%); fp8 estimate
   "336 tok/s" (333).
5. **A fabricated dead end:** while drafting the notebook it wrote that its "first instinct was SFT" for Part C. That
   was not true of its actual reasoning, so it was deleted before commit and replaced with what actually happened.
   This is exactly the "notebook written after the fact" failure the brief warns about.
6. Its first corpus-build assertion failed on real FLORES data (stray spaces in Indic files). That was a correct
   alarm, not an AI error, and the investigation became evidence for A2.

## What was verified independently of the AI's prose

- Every number in the documents was re-derived from the generated JSON/CSV, or by hand for Part B (`partB/test_partB.py`
  re-derives the headline numbers by hand arithmetic, not through `analysis.py`).
- v0's exact output was reproduced before any change, and the ablation harness is *asserted* equal to the original code.
- The FLORES license and vLLM metric names were checked against upstream sources, not taken from memory.
- 21/21 tests pass. A clean rebuild reproduces all result files byte-for-byte (see README).

## To be completed by me (the submitter) before submission

<!-- Be specific and honest; the defence will probe exactly this. -->
- Which derivations I have redone by hand myself:
- Which parts I am not yet confident defending:
- Native-speaker check of the Hindi glosses: (done / not done)
