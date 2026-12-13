# Memo: tokenizer cost by language. Do not use REPORT_v0 §1.

**To:** leadership · **Re:** routing and cost budget for Indic traffic · **Evidence:** `partA/corrected_analysis.md`

**Bottom line.** REPORT_v0's "Hindi costs 5.89× English" is wrong in method, and it misdirects the decision: for a
128k tokenizer it overstates Hindi and understates the languages that are actually expensive. It used a
tokenizer we don't serve (GPT-2), ten sentences that turned out not to be translations of each other, and a metric
(tokens per word) that doesn't hold the content constant. Measured properly, on 1012 professionally translated
sentences per language, the cost premium depends mostly on the **tokenizer**, and the problem languages are
**Kannada, Tamil, Telugu, Malayalam and Bengali, not Hindi**.

**Corrected numbers:** tokens to say the same thing, relative to English (95% CI ≈ ±1–2%).

| tokenizer | Hindi | Marathi | Bengali | Kannada | Tamil | Telugu | Malayalam |
|---|---|---|---|---|---|---|---|
| 128k-vocab analogue of our model* | 2.5× | 2.8× | 5.8× | 8.9× | 7.6× | 8.3× | 8.9× |
| Indic-optimised (Sarvam-1) | 1.1× | 1.1× | 1.3× | 1.2× | 1.2× | 1.2× | 1.4× |
| GPT-2 (what v0 used) | 7.4× | 7.9× | 9.6× | 13.6× | 15.5× | 13.0× | 15.2× |

\*We could not obtain FLM-4B's own tokenizer. The row uses an open tokenizer with the same 128k vocab size, so it is
an estimate.

**Recommendation.**
1. **Don't approve "route all Indic traffic away / budget 6× for Hindi."** Before deciding, rerun the analysis with
   FLM-4B's tokenizer. It is one command, under an hour.
2. If FLM looks like the analogue: **keep Hindi and Marathi on FLM** and budget ≈2.5–2.8× English per request.
   **Route Bengali and the four Dravidian languages to a model with an Indic-efficient tokenizer** (≤1.4×). For
   those languages FLM's 4096-token window holds only about 460–710 English-tokens' worth of content (Kannada and
   Malayalam ≈460, Bengali ≈710), so a typical long request doesn't fit at all. Per GPU, they serve 6–9× fewer
   users for the same content.
3. Route by measured per-language parity, not by "Indic vs English". The cut-off is a policy choice, not a measured
   value. The measured values fall into two groups (≤2.8× and ≥5.8×), so any cut-off between them gives the same
   split; I'd use ≈3×.

**Cost and capacity impact (if FLM looks like the analogue).** For the same conversation, Kannada traffic costs
≈8.9× English in prompt tokens, generated tokens and KV memory. So one L4's KV cache serves ≈8.9× fewer Kannada
conversations of equal content (Part B: 25 full 4096-token sequences per L4). And any Kannada content above ≈460
English-token-equivalents doesn't fit the 4096-token window at all.

**Biggest caveat.** The test text is formal, native-script, translated Wikipedia-style prose. Real chat traffic
often uses romanised or code-mixed Hindi and Kannada ("Hinglish"), which tokenizes much closer to English. So
production premiums are probably *lower* than above for those users, and higher for native-script users. Tokens are
also not quality: a routed-to model must pass a quality check before any switch.

**Monitor in production:** **tokens per grapheme (user-perceived character), per language, prompt and completion
separately**, compared with the test-set value for our tokenizer. Characters per unit of meaning are a property of
the language, so a drift in this ratio is a drift in the cost premium. The production premium can be estimated as
test premium × (production ratio ÷ test ratio).

**Trigger that this analysis is wrong:** for any language, the 7-day production tokens-per-grapheme differs from
the test-set value by **more than 25%**, or **more than 20%** of that language's traffic is in Latin script. Then
re-measure on a sample of real traffic before changing budgets or routing.
