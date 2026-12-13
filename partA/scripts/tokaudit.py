"""Shared, corrected measurement code for the Part A tokenizer audit.

Design decisions (each one is motivated by an A2 finding, see partA/README.md):
  * Text is tokenized exactly as stored: no lowercasing, no Unicode normalization.
  * Words are counted with str.split() (any whitespace run), never split(" ").
  * "Characters" are reported two ways: Unicode code points AND extended grapheme
    clusters (UAX #29, via the `regex` module's \\X), because Indic scripts put vowel
    signs and viramas in separate code points.
  * Aggregates are ratios of corpus totals (sum tokens / sum denominator), not means of
    per-line ratios; per-line distributions are reported separately.
  * Special tokens (BOS/EOS/CLS/SEP) are excluded: they are a fixed per-request cost,
    not a property of the language.
"""
from __future__ import annotations

import functools
import random
from dataclasses import dataclass, field
from pathlib import Path

import regex

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "partA" / "corpus" / "flores200"

# name -> (backend, identifier, pinned revision, description)
TOKENIZERS = {
    "gpt2": ("tiktoken", "gpt2", None, "GPT-2 byte-level BPE, 50k vocab (the v0 report's tokenizer)"),
    "o200k": ("tiktoken", "o200k_base", None, "OpenAI o200k byte-level BPE, 200k vocab"),
    "llama3-128k": ("hf", "unsloth/Llama-3.2-1B", "9535bd9b1d1dea6acafbdc4813b728796aeb28da",
                    "Llama-3 byte-level BPE, 128k vocab (open analog of the served model's 128k vocab; NOT the served tokenizer)"),
    "xlmr": ("hf", "FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
             "XLM-R SentencePiece unigram, 250k vocab, trained on CC-100 (100 langs incl. all 8 here)"),
    "muril": ("hf", "google/muril-base-cased", "afd9f36c7923d54e97903922ff1b260d091d202f",
              "MuRIL WordPiece, Indic-specific (17 Indian languages + English)"),
    "sarvam1": ("hf", "sarvamai/sarvam-1", "e9607337286ddf496d4a2562b194e489dcf3feea",
                "Sarvam-1 tokenizer, Indic-optimized decoder LM tokenizer"),
}

LANGS = ["eng_Latn", "hin_Deva", "mar_Deva", "ben_Beng", "kan_Knda", "tam_Taml", "tel_Telu", "mal_Mlym"]
_GRAPHEME = regex.compile(r"\X")


@dataclass
class Encoder:
    name: str
    encode: callable
    unk_id: int | None = None


@functools.lru_cache(maxsize=None)
def load_encoder(name: str) -> Encoder:
    backend, ident, rev, _ = TOKENIZERS[name]
    if backend == "tiktoken":
        import tiktoken

        enc = tiktoken.get_encoding(ident)
        # disallowed_special=() : treat "<|endoftext|>" in user text as plain text
        # instead of raising (v0 would crash on such input).
        return Encoder(name, lambda s: enc.encode(s, disallowed_special=()), None)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(ident, revision=rev)
    return Encoder(name, lambda s: tok.encode(s, add_special_tokens=False), tok.unk_token_id)


def graphemes(s: str) -> int:
    return len(_GRAPHEME.findall(s))


def read_corpus(lang: str, split: str = "devtest") -> list[str]:
    return (CORPUS / split / f"{lang}.txt").read_text("utf-8").splitlines()


@dataclass
class SentStats:
    tokens: list[int] = field(default_factory=list)
    unks: list[int] = field(default_factory=list)
    words: list[int] = field(default_factory=list)
    graphemes: list[int] = field(default_factory=list)
    codepoints: list[int] = field(default_factory=list)
    bytes: list[int] = field(default_factory=list)


def measure(lines: list[str], enc: Encoder) -> SentStats:
    st = SentStats()
    for s in lines:
        ids = enc.encode(s)
        st.tokens.append(len(ids))
        st.unks.append(sum(1 for i in ids if enc.unk_id is not None and i == enc.unk_id))
        st.words.append(len(s.split()))
        st.graphemes.append(graphemes(s))
        st.codepoints.append(len(s))
        st.bytes.append(len(s.encode("utf-8")))
    return st


def ratio_of_sums(num: list[int], den: list[int], idx=None) -> float:
    if idx is None:
        return sum(num) / sum(den)
    return sum(num[i] for i in idx) / sum(den[i] for i in idx)


def paired_bootstrap_ci(num: list[int], den: list[int], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """95% CI for sum(num)/sum(den) resampling *sentence indices* jointly, so the
    parallel alignment between the two languages is preserved in every resample."""
    rng = random.Random(seed)
    n = len(num)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(ratio_of_sums(num, den, idx))
    vals.sort()
    return vals[int(alpha / 2 * n_boot)], vals[int((1 - alpha / 2) * n_boot) - 1]


def quantile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)
