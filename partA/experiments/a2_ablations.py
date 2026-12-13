#!/usr/bin/env python3
"""A2: isolate every suspected issue in fertility.py, one flag at a time.

`analyze_v0` is a parameterized copy of the original `read_lines` + `analyze`. With all
flags at their defaults it must reproduce the original byte-for-byte; this is asserted
against the untouched original module before any ablation is run. Then each ablation
flips exactly ONE flag, so each delta is attributable to that one line.

    python partA/experiments/a2_ablations.py            # writes partA/results/a2_ablations.{json,md}
"""
from __future__ import annotations

import importlib.util
import io
import json
import re
import subprocess
import sys
import unicodedata
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tokaudit import ROOT, graphemes, load_encoder, read_corpus  # noqa: E402

ORIG = ROOT / "starter_kit_original" / "fertility.py"
SAMPLES = {"eng": ROOT / "starter_kit_original/corpus_sample/eng_sample.txt",
           "hin": ROOT / "starter_kit_original/corpus_sample/hin_sample.txt"}
OUT = ROOT / "partA" / "results"


def load_original():
    spec = importlib.util.spec_from_file_location("fertility_v0", ORIG)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_lines_v0(raw_lines, nfc=True):
    out = []
    for raw in raw_lines:
        line = raw.strip()
        if not line:
            continue
        if nfc:
            line = unicodedata.normalize("NFC", line)
        out.append(line)
    return out


def analyze_v0(lines, encode, *, split_mode="space", lower=True, char_unit="codepoint", agg="mean_of_ratios"):
    T, W, C = [], [], []
    for line in lines:
        if lower:
            line = line.lower()
        T.append(len(encode(line)))
        W.append(len(line.split(" ")) if split_mode == "space" else len(line.split()))
        C.append(len(line) if char_unit == "codepoint" else graphemes(line))
    if agg == "mean_of_ratios":
        n = len(T)
        return sum(t / w for t, w in zip(T, W)) / n, sum(t / c for t, c in zip(T, C)) / n
    return sum(T) / sum(W), sum(T) / sum(C)


ABLATIONS = {
    "v0 (original)": {},
    "split() not split(' ')": {"split_mode": "any"},
    "no lower()": {"lower": False},
    "no NFC": {"nfc": False},
    "graphemes not code points": {"char_unit": "grapheme"},
    "ratio of sums": {"agg": "ratio_of_sums"},
}


def run(raw_by_lang, encode, **flags):
    nfc = flags.pop("nfc", True)
    return {lang: analyze_v0(read_lines_v0(raw, nfc=nfc), encode, **flags) for lang, raw in raw_by_lang.items()}


def table(raw_by_lang, enc_name):
    encode = load_encoder(enc_name).encode
    base = run(raw_by_lang, encode)
    rows = []
    for name, flags in ABLATIONS.items():
        res = run(raw_by_lang, encode, **dict(flags))
        row = {"ablation": name}
        for lang, (f, c) in res.items():
            row[f"{lang}_fert"] = f
            row[f"{lang}_tpc"] = c
            row[f"{lang}_fert_delta_pct"] = 100 * (f - base[lang][0]) / base[lang][0]
            row[f"{lang}_tpc_delta_pct"] = 100 * (c - base[lang][1]) / base[lang][1]
        rows.append(row)
    return rows


def assert_identity():
    """Defaults must equal the original module's own analyze()/read_lines()."""
    mod = load_original()
    enc = mod.load_tokenizer("gpt2")
    for lang, p in SAMPLES.items():
        want = mod.analyze(mod.read_lines(str(p)), enc)
        got = analyze_v0(read_lines_v0(p.read_text("utf-8").splitlines()), enc)
        assert want == got, (lang, want, got)


def seed_experiment():
    """Run the original CLI as-is and with `random.seed(1337)` deleted; compare stdout."""
    src = ORIG.read_text("utf-8")
    uses = [m.start() for m in re.finditer(r"\brandom\.", src)]
    patched = src.replace("random.seed(1337)  # reproducibility\n", "")
    assert patched != src
    args = [f"--corpus=eng={SAMPLES['eng']}", f"--corpus=hin={SAMPLES['hin']}", "--tokenizer=gpt2"]
    outs = []
    for code in (src, patched):
        outs.append(subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True,
                                   encoding="utf-8", check=True).stdout)
    return {"random_dot_occurrences_in_source": len(uses), "stdout_identical_without_seed": outs[0] == outs[1],
            "stdout": outs[0]}


def special_tokens_experiment(raw_by_lang):
    """add_special_tokens=False vs True for an HF tokenizer (XLM-R adds <s> ... </s>)."""
    from transformers import AutoTokenizer
    from tokaudit import TOKENIZERS
    _, ident, rev, _ = TOKENIZERS["xlmr"]
    tok = AutoTokenizer.from_pretrained(ident, revision=rev)
    out = {}
    for flag in (False, True):
        res = run(raw_by_lang, lambda s, f=flag: tok.encode(s, add_special_tokens=f))
        out[f"add_special_tokens={flag}"] = {l: v[0] for l, v in res.items()}
    return out


def split_space_stats(raw_by_lang):
    out = {}
    for lang, raw in raw_by_lang.items():
        lines = read_lines_v0(raw)
        empties = sum(l.split(" ").count("") for l in lines)
        out[lang] = {"lines": len(lines), "lines_with_double_space": sum("  " in l for l in lines),
                     "phantom_empty_words": empties, "true_words": sum(len(l.split()) for l in lines)}
    return out


def nfc_stats(raw_by_lang):
    out = {}
    for lang, raw in raw_by_lang.items():
        lines = [r.strip() for r in raw if r.strip()]
        changed = [l for l in lines if unicodedata.normalize("NFC", l) != l]
        cp_before = sum(len(l) for l in lines)
        cp_after = sum(len(unicodedata.normalize("NFC", l)) for l in lines)
        out[lang] = {"lines_changed_by_NFC": len(changed), "codepoints_before": cp_before, "codepoints_after": cp_after}
    return out


def fmt_md(rows, langs):
    head = "| ablation | " + " | ".join(f"{l} tok/word (Δ%) | {l} tok/char (Δ%)" for l in langs) + " | ratio " + "/".join(langs[1:2] + langs[:1]) + " (fert) |"
    sep = "|" + "---|" * (2 + 2 * len(langs))
    lines = [head, sep]
    for r in rows:
        cells = [r["ablation"]]
        for l in langs:
            cells.append(f"{r[l + '_fert']:.3f} ({r[l + '_fert_delta_pct']:+.1f}%)")
            cells.append(f"{r[l + '_tpc']:.3f} ({r[l + '_tpc_delta_pct']:+.1f}%)")
        cells.append(f"{r[langs[1] + '_fert'] / r[langs[0] + '_fert']:.2f}x")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    assert_identity()
    results = {"identity_check": "analyze_v0 defaults == original analyze() on both samples (asserted)"}

    samples = {l: p.read_text("utf-8").splitlines() for l, p in SAMPLES.items()}
    flores_langs = ["eng_Latn", "hin_Deva", "kan_Knda", "tam_Taml", "ben_Beng"]
    flores = {l: read_corpus(l) for l in flores_langs}

    results["samples_gpt2"] = table(samples, "gpt2")
    results["flores_gpt2"] = table(flores, "gpt2")
    results["flores_xlmr"] = table(flores, "xlmr")
    results["seed"] = seed_experiment()
    results["special_tokens_samples_xlmr"] = special_tokens_experiment(samples)
    results["special_tokens_flores_xlmr"] = special_tokens_experiment({l: flores[l] for l in ["eng_Latn", "hin_Deva"]})
    results["split_space_stats"] = {**split_space_stats(samples), **split_space_stats(flores)}
    results["nfc_stats"] = {**nfc_stats(samples), **nfc_stats(flores)}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "a2_ablations.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), "utf-8")
    md = ["# A2 ablations (generated by partA/experiments/a2_ablations.py; do not edit)\n",
          "Each row flips exactly one flag relative to v0. Δ% is relative to the v0 row.\n",
          "## Original sample corpora, gpt2 (the numbers in REPORT_v0)\n", fmt_md(results["samples_gpt2"], ["eng", "hin"]),
          "\n## FLORES-200 devtest, gpt2\n", fmt_md(results["flores_gpt2"], flores_langs),
          "\n## FLORES-200 devtest, xlmr\n", fmt_md(results["flores_xlmr"], flores_langs),
          "\n## random.seed(1337)\n```\n" + json.dumps({k: v for k, v in results["seed"].items() if k != "stdout"}, indent=2) + "\n```",
          "\n## add_special_tokens (xlmr, v0 pipeline, tok/word)\n```\n" + json.dumps(
              {"samples": results["special_tokens_samples_xlmr"], "flores": results["special_tokens_flores_xlmr"]}, indent=2) + "\n```",
          "\n## split(' ') phantom words\n```\n" + json.dumps(results["split_space_stats"], indent=2) + "\n```",
          "\n## NFC effect on text\n```\n" + json.dumps(results["nfc_stats"], indent=2) + "\n```\n"]
    (OUT / "a2_ablations.md").write_text("\n".join(md), "utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
