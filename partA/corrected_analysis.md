# A3 — Corrected cross-language analysis

Reproduce: `& $PY partA/scripts/analyze.py` (≈2 min on CPU). Full tables are in `results/a3_results.md` and raw
numbers in `results/a3_metrics.csv`. Data: FLORES-200 devtest, 1012 aligned sentences × 8 languages, with the dev
split (997 sentences) as replication. Text is tokenized as stored: no lowercasing and no normalisation. Special
tokens are excluded. Every aggregate is a ratio of corpus totals.

## Tokenizers

| key | type, vocab | why it's here |
|---|---|---|
| gpt2 | byte-level BPE, 50,257 | v0's tokenizer (baseline) |
| o200k | byte-level BPE, 200,019 | modern large-vocab general tokenizer |
| llama3-128k | byte-level BPE, 128,256 (`unsloth/Llama-3.2-1B` @9535bd9) | **closest open analogue to the served FLM-4B (128k vocab). It is not FLM's tokenizer.** |
| xlmr | SentencePiece unigram, 250,002 (@e73636d) | multilingual; trained on CC-100, which covers all 8 languages |
| muril | WordPiece, 197,285 (@afd9f36) | Indic-specific (17 Indian languages + English). Has `[UNK]`: 131 Telugu tokens map to UNK, a small undercount. |
| sarvam1 | SentencePiece/BPE, 68,096 (@e960733) | Indic-optimised *decoder* tokenizer, i.e. one that actually serves generation |

I don't call a tokenizer "Indic-aware" because it handles Unicode. Byte-level BPE (gpt2) encodes any text, but on
Kannada it spends almost one token per UTF-8 byte (tok/byte 0.98). The evidence for "Indic-aware" is the parity
table below.

## Headline: token parity vs English on the same content

Parity(L) = Σ tokens(L) ÷ Σ tokens(eng) over the same 1012 parallel sentences. Bracketed values are 95%
paired-bootstrap CIs, which resample sentence indices jointly so alignment is kept.

| tokenizer | hin | mar | ben | kan | tam | tel | mal |
|---|---|---|---|---|---|---|---|
| gpt2 | 7.41 [7.33–7.50] | 7.86 | 9.56 | 13.59 [13.43–13.74] | 15.54 | 12.97 | 15.16 |
| o200k | 1.57 | 1.82 | 1.70 | 1.97 | 1.98 | 1.93 | 1.96 |
| **llama3-128k** | **2.52 [2.49–2.55]** | **2.80** | **5.76** | **8.86 [8.75–8.96]** | **7.65** | **8.29** | **8.94** |
| xlmr | 1.25 | 1.22 | 1.37 | 1.35 | 1.35 | 1.32 | 1.38 |
| muril | 1.16 | 1.06 | 1.01 | 1.07 | 1.06 | 1.20 | 1.18 |
| sarvam1 | 1.14 | 1.07 | 1.28 | 1.22 | 1.16 | 1.15 | 1.36 |

- **Replication:** on the independent dev split (997 different sentences) all 42 non-English cells agree within
  **2.6% relative**. The worst relative gap is sarvam1 kan, 1.22 vs 1.25; the largest absolute gap is gpt2 tam,
  15.54 vs 15.43.
- **Per-sentence spread:** using llama3-128k on Kannada, the median sentence costs 8.82× English, with p10–p90 of
  6.85–11.45×. That is the range one request can realistically land in.
- **Tokenizer dominates script:** on identical Hindi text, parity ranges from 1.14 to 7.41 across tokenizers. For the
  128k analogue the problem is **not Hindi (2.5×) but the Dravidian languages and Bengali (5.8–8.9×)**. v0's
  framing of "Indic vs English" hides a 3.5× spread *within* Indic.

## Same data, other denominators (and why they mislead)

| denominator | what it holds constant | hin/eng with llama3-128k | kan/eng with llama3-128k | problem for cross-language cost |
|---|---|---|---|---|
| whitespace word (v0's fertility) | orthographic words | 2.15× | 12.05× | words per unit of content vary 0.68–1.17× across these languages (agglutination, separate postpositions) |
| grapheme cluster | user-perceived characters | 3.87× | 12.93× | Indic needs 0.58–0.76× as many graphemes for the same content, and UAX#29 itself splits Kannada conjuncts but not Devanagari ones |
| UTF-8 byte | storage size | 0.99× | 3.12× | Indic code points are 3 bytes, so a byte denominator makes good tokenizers look *better* on Indic than on English (xlmr 0.11 vs 0.23 tok/byte) |
| parallel sentence (**parity**) | **meaning** | **2.52×** | **8.86×** | only as good as the translation, and translationese is the caveat |

The ratios in the first three rows are tok/unit(L) ÷ tok/unit(eng), computed from `a3_results.md`. For example,
grapheme hin: 0.797 / 0.206 = 3.87. Each script-unit denominator answers "how dense is the tokenizer per unit of
*this script*". That is useful for *within*-language monitoring, but the units are not the same amount of
information across languages. **The four denominators give four different rankings of the same data.**

**Preprocessing sensitivity** (`results/a3_sensitivity.csv`): collapsing internal double spaces changes parity by
≤ 1.7% (sarvam1 kan 1.215 → 1.195). NFC changes it by ≤ 1.5% for gpt2, llama3 and xlmr, but by **−13% for sarvam1
Bengali** (1.28 → 1.12). Whatever normalisation the production stack applies must also be applied when measuring.

## The single number for a routing-and-cost decision

> **Token parity: tokens needed to express the same content in language L, divided by tokens for English,
> measured with the production model's own tokenizer on parallel text drawn from (or validated against) production
> traffic.**

**Why.** Every cost in the serving stack is priced per token: prompt tokens (prefill compute), generated tokens
(decode steps), KV-cache bytes (114,688 B/token, Part B) and context-window slots (4096 max). A user asking the same
thing in Kannada instead of English moves *all* of these by the parity factor, because their request is the same
content. The question "what does the denominator hold constant" has one acceptable answer for a cost decision:
**meaning**. Only parallel text holds meaning constant. Words, graphemes and bytes hold orthography constant, and
orthography is precisely what differs between languages.

**Scope and limits of the number.**
1. *Tokenizer-specific.* It must be measured with FLM's tokenizer. If FLM tokenizes like the 128k analogue, Hindi
   is ≈2.5× and Kannada ≈8.9×. The analysis is a one-command rerun once the tokenizer is available:
   `fertility_v1.py --parallel --tokenizer hf:<flm-repo>`.
2. *It's a ratio of tokens, not of dollars.* Cost per token is not constant. Decode steps get slower as context grows
   (Part B: each extra 3840-token sequence adds ≈2.2 ms per step), so long Kannada contexts cost *more* than
   parity × English, never less.
3. *Capacity and context.* With max_model_len 4096, a Kannada user gets the content equivalent of 4096 / 8.86 ≈ 460
   English tokens. An English-sized 3584-in/512-out request becomes ≈32k/4.5k tokens and **does not fit at all**. Per
   GPU, KV memory per unit of content rises by the same factor, so an L4 serves ≈8.86× fewer Kannada conversations of
   equal content. This holds only in KV-memory terms: a Kannada equivalent of a full 4096-token English context
   (≈36k tokens) cannot exist under max_model_len 4096.
4. *Input and output.* Parity applies to both if the reply carries the same content, but outputs are priced per
   generated token and are the slower phase (Part B). Output-side parity should be checked on real model outputs.
   Generation may phrase things differently from human translators.
5. *Domain.* FLORES is formal and native-script. Romanised or code-mixed queries (common in chat) will tokenize
   much closer to English. Production parity could be *lower* than these numbers for that reason.

## What changes versus REPORT_v0

| REPORT_v0 | corrected |
|---|---|
| Hindi costs 5.89× English (gpt2, non-parallel samples, tok/word) | with gpt2 itself the honest number is 7.41×. With the 128k analogue it is 2.52×, and with Indic-aware tokenizers 1.14–1.25×. |
| tok/char 7.0× "confirms" the result | the same numerator over a different unit; graphemes would give 10.8×. That is not corroboration. |
| "a property of the script, not the tokenizer" | falsified: a 6.5× spread across tokenizers on identical text |
| "route all Indic traffic to a separate Indic stack; budget 6× for Hindi" | Hindi is not the problem for a 128k tokenizer. The Dravidian languages and Bengali are (5.8–8.9×), and they are also the ones whose content no longer fits in a 4096 context. See `memo.md`. |
