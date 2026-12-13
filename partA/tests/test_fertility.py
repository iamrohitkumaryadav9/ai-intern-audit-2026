"""Regression tests for the A2 findings. Each v0 defect has a test that FAILS on v0's
behaviour and passes on v1; each 'harmless' verdict has a test showing zero effect.

    python -m pytest partA/tests -q
"""
import hashlib
import importlib.util
import json
import random
import sys
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "partA" / "scripts"))
sys.path.insert(0, str(ROOT / "partA" / "experiments"))

import fertility_v1 as v1  # noqa: E402
from tokaudit import graphemes, load_encoder, paired_bootstrap_ci, ratio_of_sums  # noqa: E402


@pytest.fixture(scope="module")
def v0():
    spec = importlib.util.spec_from_file_location("fertility_v0", ROOT / "starter_kit_original" / "fertility.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def gpt2():
    return load_encoder("gpt2").encode


# ---------- confirmed defects ----------

def test_split_space_counts_phantom_words(v0, gpt2):
    """BUG 1: split(' ') turns a double space into an empty 'word'."""
    line = "keep the books  in the cupboard"  # 6 real words, one double space
    fert_v0, _ = v0.analyze([line], gpt2)
    n_tok = len(gpt2(line))
    assert fert_v0 == pytest.approx(n_tok / 7)          # v0 divides by 7
    assert v1.count_words(line) == 6                     # v1 divides by 6
    assert v1.count_words(line, split_space=True) == 7   # the ablation flag reproduces v0


def test_lowercasing_changes_english_tokens_only(v0, gpt2):
    """BUG 2: v0 tokenizes lowercased text, which production never sends; Indic is unaffected."""
    eng = "NASA and ISRO announced a joint mission update."
    hin = "बच्चे मैदान में क्रिकेट खेल रहे हैं।"
    assert len(gpt2(eng.lower())) != len(gpt2(eng))      # cased vocab: counts differ
    assert hin.lower() == hin                            # no case in Devanagari -> one-sided bias
    assert v1.prepare(eng) == eng                        # v1 tokenizes as sent


def test_ratio_of_sums_not_mean_of_ratios():
    """Methodological (minor): cost is proportional to total tokens, so aggregate as sum/sum."""
    tokens, words = [10, 1], [10, 2]   # one long line, one short line
    mean_of_ratios = (10 / 10 + 1 / 2) / 2
    assert mean_of_ratios == 0.75
    assert ratio_of_sums(tokens, words) == pytest.approx(11 / 12)


# ---------- denominators / Unicode ----------

def test_codepoints_vs_graphemes_devanagari():
    """Code points over-count Indic 'characters' relative to user-perceived clusters."""
    w = "नमस्ते"
    assert len(w) == 6
    assert graphemes(w) == 3            # न | म | स्ते  (UAX#29 incl. Unicode 15.1 GB9c conjunct rule)
    assert graphemes("hello") == len("hello")


def test_grapheme_rule_is_script_dependent():
    """Documented caveat: Kannada viramas are not GB9c linkers, so conjuncts split."""
    assert graphemes("ಕನ್ನಡ") == 4     # ಕ | ನ್ | ನ | ಡ
    assert graphemes("क्ष") == 1


def test_parity_is_content_constant_identity():
    """fertility_ratio == parity / words_ratio: the identity behind the conceptual flaw."""
    t_eng, w_eng, t_l, w_l = 1000, 800, 8860, 590
    parity = t_l / t_eng
    fert_ratio = (t_l / w_l) / (t_eng / w_eng)
    assert fert_ratio == pytest.approx(parity / (w_l / w_eng))


def test_bootstrap_ci_brackets_point_estimate():
    rng = random.Random(1)
    den = [rng.randint(10, 40) for _ in range(300)]
    num = [int(d * 2.5) + rng.randint(-3, 3) for d in den]
    lo, hi = paired_bootstrap_ci(num, den, n_boot=500)
    assert lo < ratio_of_sums(num, den) < hi


# ---------- things that LOOK suspicious but are harmless ----------

def test_random_seed_is_dead_code(v0, gpt2):
    """HARMLESS: `random` is never used; analyze() is deterministic regardless of RNG state."""
    src = (ROOT / "starter_kit_original" / "fertility.py").read_text("utf-8")
    assert src.count("random.") == 1                      # only the seed call itself
    lines = ["The train arrived exactly on time.", "ट्रेन ठीक समय पर पहुँची।"]
    random.seed(0)
    a = v0.analyze(lines, gpt2)
    random.seed(999)
    b = v0.analyze(lines, gpt2)
    assert a == b


def test_nfc_is_noop_on_v0_samples(v0):
    """HARMLESS for the reported numbers: no sample line changes under NFC."""
    for name in ("eng_sample.txt", "hin_sample.txt"):
        for ln in (ROOT / "starter_kit_original" / "corpus_sample" / name).read_text("utf-8").splitlines():
            assert unicodedata.normalize("NFC", ln) == ln


def test_add_special_tokens_false_is_correct():
    """CORRECT as written: specials are a fixed per-request cost, not a language property."""
    enc = load_encoder("llama3-128k").encode
    from transformers import AutoTokenizer
    from tokaudit import TOKENIZERS
    _, ident, rev, _ = TOKENIZERS["llama3-128k"]
    tok = AutoTokenizer.from_pretrained(ident, revision=rev)
    s = "The train arrived exactly on time."
    assert len(tok.encode(s, add_special_tokens=True)) == len(enc(s)) + 1   # +<|begin_of_text|>


# ---------- latent robustness issues (do not affect the reported numbers) ----------

def test_v0_crashes_on_special_token_text_v1_does_not(v0):
    s = "Our docs mention <|endoftext|> as a marker."
    with pytest.raises(ValueError):
        v0.load_tokenizer("gpt2")(s)
    assert len(load_encoder("gpt2").encode(s)) > 0


def test_bom_is_not_tokenized_by_v1(tmp_path):
    p = tmp_path / "bom.txt"
    p.write_bytes("﻿hello world\n".encode("utf-8"))
    assert v1.read_lines(str(p)) == ["hello world"]


# ---------- corpus integrity ----------

def test_corpus_manifest_matches_files():
    man = json.loads((ROOT / "partA/corpus/flores200/MANIFEST.json").read_text("utf-8"))
    for split, info in man["splits"].items():
        counts = set()
        for code, meta in info["languages"].items():
            p = ROOT / "partA/corpus/flores200" / split / f"{code}.txt"
            assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["sha256"], p
            counts.add(len(p.read_text("utf-8").splitlines()))
        assert counts == {info["n_metadata_rows"]}, (split, counts)   # alignment preserved


def test_v1_cli_parity_on_tiny_parallel_input(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("hello world\nhello\n", encoding="utf-8")
    b.write_text("hello world hello world\nhello hello\n", encoding="utf-8")
    res = v1.main(["--parallel", "--tokenizer", "gpt2", "--corpus", f"a={a}", "--corpus", f"b={b}"])
    assert res["b"]["tokens"] == 2 * res["a"]["tokens"]
