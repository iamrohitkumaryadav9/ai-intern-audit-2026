# Part A — Tokenizer audit

| file | what |
|---|---|
| `scripts/build_corpus.py` | A1: builds the corpus from the official FLORES-200 tarball (stdlib only, sha256-checked) |
| `scripts/corpus_stats.py` | A1: sentence-length and script statistics → `results/a1_corpus_stats.md` |
| `experiments/a2_ablations.py` | A2: one-flag-at-a-time ablation of v0 → `results/a2_ablations.{md,json}` |
| `experiments/a2_sample_parallelism.py` | A2: are the v0 samples parallel? → `results/a2_sample_parallelism.json` |
| `scripts/tokaudit.py` | shared measurement code (tokenizer registry, denominators, bootstrap) |
| `scripts/analyze.py` | A3: 6 tokenizers × 8 languages × 5 denominators → `results/a3_*` |
| `scripts/fertility_v1.py` | corrected drop-in CLI (also used for the live demo) |
| `tests/test_fertility.py` | regression tests: one per confirmed defect, plus one per "harmless" verdict |
| `corrected_analysis.md` | A3 write-up and the decision metric |
| `memo.md` | A4 one-page memo |

---

## A1 — Evaluation corpus

**Source.** FLORES-200 (NLLB Team, Meta AI), official release
`https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`, sha256
`b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6` (checked by the build script).
License: CC-BY-SA 4.0, verified on the facebookresearch/flores GitHub README. The tarball README does not state it.

**Languages (FLORES codes):** `eng_Latn`, `hin_Deva`, `mar_Deva`, `ben_Beng`, plus the Dravidian languages
`kan_Knda`, `tam_Taml`, `tel_Telu` and `mal_Mlym`. That covers 4 Dravidian languages (2 were required) and 6 scripts.
Marathi, Bengali, Telugu and Tamil were added because they are Part C's target languages and cost nothing extra.

**Size.** `devtest` (primary) has 1012 sentences per language; `dev` (replication only) has 997. Both are
**sentence-aligned** across all 8 languages (the build asserts equal line counts, which match the metadata rows).
Total: 8 × 2009 = 16,072 sentences.

**Domain.** The English source sentences come from Wikinews (341 in devtest), Wikibooks/Wikijunior (351) and
Wikivoyage (320). They were professionally translated *from English* into every other language.

**Preprocessing (and why).** I removed the trailing newline and trimmed leading/trailing ASCII spaces. Nothing else:
no Unicode normalisation, no case folding, no internal-whitespace collapsing, and no lines dropped. Edge trimming
was a measured decision, not a default. My first build asserted "no edge whitespace" and failed, because stray
spaces occur in **Indic files only** (devtest: mar 184/1012 lines, kan 83, tel 30, hin 18, eng 0). Left in, they
would add whitespace tokens to Indic languages only. All counts are in `corpus/flores200/MANIFEST.json`, which also
holds per-file sha256 values.

**Integrity checks** (all in the manifest):
- strict UTF-8 decode and no BOM;
- 0 duplicate lines in any file;
- **0 exact overlap between dev and devtest**, so the replication split is independent;
- lines not in NFC are *recorded, not changed* (hin 93, ben 609, others ≤ 10). Precomposed nukta letters are NFC
  composition exclusions.
- internal double spaces are kept and counted (eng 0, kan 208/1012 lines). This becomes evidence in A2.

**Corpus characteristics** (`results/a1_corpus_stats.md`):

| | eng | hin | mar | ben | kan | tam | tel | mal |
|---|---|---|---|---|---|---|---|---|
| median words/sentence | 21 | 25 | 18 | 18 | 15 | 16 | 16 | 14 |
| Latin share of letters | 100% | 0.3% | 0.3% | 0.4% | 0.4% | 0.4% | 2.4% | 0.2% |

Morphology shows up directly in the word counts. Hindi is analytic, with postpositions and auxiliaries as separate
words, so it has 17% *more* words than English for the same content. The agglutinative Dravidian languages have
23–32% *fewer*.

**What this corpus cannot tell us.** FLORES is formal, encyclopedic and travel-guide prose, and every non-English
sentence is a translation *from English* (translationese: more literal, more loanwords, English-shaped clause
structure). It contains almost no code-mixing or romanised Indic: 0.2–2.4% Latin letters. In real Indian chat
traffic, Hinglish and Latin-script Hindi or Kannada are common, and they tokenize like English-ish Latin text, not
like Devanagari. It has no conversational register, no multi-turn context and no model *outputs*. There is one
reference translation per language, so a translator's style (and tooling quirks such as Kannada's double spaces) is
baked into the counts. 1012 sentences is plenty for precision: paired-bootstrap 95% CIs on parity are ±1–2%, and the
dev split replicates within 0.03. So **sample size is not the binding limitation; domain and register are.**
Parity numbers from this corpus are a defensible estimate for formal native-script text. For production chat they
are an estimate to be validated, not a measurement. Finally, I could not measure the served model's own tokenizer
(FLM-4B is not available). Every claim about the served model goes through an open 128k-vocab analogue, labelled
as such.

---

## A2 — Audit of `fertility.py` and its metric

Method: `experiments/a2_ablations.py` contains `analyze_v0`, a parameterised copy of v0. With default flags it is
**asserted equal** to the untouched original `analyze()` on both samples, and then exactly one flag is flipped per
row. The baseline is v0's own output: eng 1.27 / 0.226, hin 7.45 / 1.579, "5.89×" (`results/baseline_original_gpt2.txt`).

| # | Finding (line) | Classification | v0 | After fixing only this | Distortion (direction, size) | Evidence |
|---|---|---|---|---|---|---|
| 1 | `words = line.split(" ")` (l.62): a double space creates an empty "word" | **Code bug** | samples eng 1.265, hin 7.448 | 1.283, 7.598 | fertility under-counted. Samples −1.4% eng, −2.0% hin. FLORES: **kan −2.0% (377 phantom words), eng 0.0%**, tam −0.5%, so the bias is language-skewed | a2_ablations.md; `test_split_space_counts_phantom_words` |
| 2 | `line = line.lower()` (l.60): tokenizes text production never sends | **Code bug (measurement)** | eng 1.265 | 1.229 | English tokens *inflated* +2.9% (FLORES +3.5%). Devanagari has no case, so Indic is 0%: hin/eng ratio **understated, 5.89 → 6.06** | a2_ablations.md; `test_lowercasing_changes_english_tokens_only` |
| 3 | Samples called "parallel line-by-line" (REPORT_v0) | **Data / claim error** | treated as parallel | 0/9 English entities appear in the Hindi; 1/10 lines aligned; 5/10 Hindi lines have no counterpart | gpt2 hin/eng token ratio 4.78 (all lines) vs 5.15 (matched pairs only). The comparison is undefined, not just biased. | a2_sample_parallelism.json; `experiments/sample_alignment.tsv` (glosses are the AI agent's, to be confirmed by a native speaker) |
| 4 | **Conceptual:** "Hindi fertility 5.89× worse ⇒ serving Hindi costs ~6× more per request" | **Wrong quantity for the claim** | tokens per whitespace word | tokens for the *same content* (parity) | Exact identity: *fertility ratio = parity ÷ words ratio*. Words per unit of content differ by language (hin 1.17×, kan 0.74×, mal 0.68× of English). FLORES gpt2: hin 6.33 vs parity 7.41 (**understates by 15%**); kan 18.48 vs 13.59 (**overstates by 36%**). The sign flips by language. | a3_results.md; `test_parity_is_content_constant_identity` |
| 5 | **Conceptual:** "tok/char 7.0× agrees, which *confirms* the per-word number" (`len(line)` = code points) | **Denominator error / false corroboration** | tok/char hin 1.579 | per grapheme: 2.450 | Indic tok/char changes **+53% to +60%** depending only on what "character" means; English 0%. The hin/eng ratio moves from 7.0× to **10.8×**. Both metrics share the numerator, so their "agreement" is not independent evidence. | a2_ablations.md |
| 6 | "A property of the script, not the tokenizer" | **Falsified claim** | gpt2 | same FLORES text | parity hin: gpt2 7.41, llama3-128k 2.52, xlmr 1.25, muril 1.16, sarvam1 1.14. A 6.5× spread on identical text means the tokenizer dominates | a3_results.md |
| 7 | gpt2 (50k vocab) used to price a model with a 128k vocab | **Scope error** | gpt2 | 128k-vocab analogue | Hindi parity 7.41 → 2.52; Kannada 13.59 → 8.86 | a3_results.md |
| 8 | Mean of per-line ratios (l.64–67) instead of ratio of totals | **Minor methodological** | — | ratio of sums | ≤1.4% on every cell; the ratio barely moves (5.89 → 5.91) | a2_ablations.md; `test_ratio_of_sums_not_mean_of_ratios` |

All three code-level fixes together (`fertility_v1.py` on the same samples) move the headline from 5.89× to
**6.11×** (tok/word eng 1.231, hin 7.525). The code bugs are real but worth about 4%. The large errors are rows 3–7.

**Looks suspicious, but harmless (measured):**

| line | why it looks wrong | experiment | result | verdict |
|---|---|---|---|---|
| `random.seed(1337)  # reproducibility` (l.25) | seeds an RNG "for reproducibility" | ran the original CLI with the line deleted; grepped the source | stdout **byte-identical**; `random.` occurs once in the file | **Harmless dead code** (`test_random_seed_is_dead_code`) |
| `add_special_tokens=False` (l.33) | looks like it under-counts tokens | xlmr with True vs False | True inflates tok/word by +21% (eng) and +24% (hin) on short lines | **Correct as written.** BOS/EOS are a fixed per-request cost, not a language property (`test_add_special_tokens_false_is_correct`) |
| `unicodedata.normalize("NFC", line)` (l.49) | normalisation can change Indic text | ablation; count of changed lines | **0 sample lines change**, so v0's numbers are identical. FLORES gpt2 tok/word: hin −0.1%, ben −0.5% | **Harmless for the reported numbers.** NFC is canonical equivalence and a defensible policy. One caveat found in A3: some tokenizers are not normalisation-invariant (sarvam1 Bengali parity 1.28 → 1.12 under NFC), so the policy must mirror production. |

**Latent robustness issues (verified; they don't affect any reported number, so they aren't counted as flaws
above):** v0 raises `ValueError` on user text containing `<|endoftext|>` (tiktoken's default `disallowed_special`).
v0 opens files as `utf-8`, not `utf-8-sig`, so a BOM survives `strip()` and costs 3 gpt2 tokens. Both are fixed in
v1 and covered by tests.

**Scope note.** I make no claim about lines I didn't test. `strip()` plus skipping empty lines, the
`split("=", 1)` parsing, and using the first corpus as the comparison base all behave as intended on every input
used here.
