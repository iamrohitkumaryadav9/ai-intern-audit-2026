#!/usr/bin/env python3
"""fertility_v1.py -- corrected replacement for starter_kit_original/fertility.py.

Same CLI shape as v0 (`--corpus LANG=PATH` repeatable, `--tokenizer`), plus:
  * reports tokens per word / grapheme / code point / byte / line, as ratios of totals;
  * when every corpus has the same number of lines (--parallel, checked), reports
    PARITY = total tokens(lang) / total tokens(first corpus): the cost of saying the same
    thing, which is the number to use for routing/cost decisions;
  * --text LANG=STRING lets you measure an ad-hoc sentence (used in the live demo);
  * v0 behaviours are available behind explicit flags, for ablations only:
      --v0-lowercase, --v0-split-space, --nfc

Tokenizer spec: a key of tokaudit.TOKENIZERS (gpt2, o200k, llama3-128k, xlmr, muril,
sarvam1), "tiktoken:<encoding>", or "hf:<repo_id>".

Example:
  python partA/scripts/fertility_v1.py --parallel --tokenizer llama3-128k \
      --corpus eng=partA/corpus/flores200/devtest/eng_Latn.txt \
      --corpus kan=partA/corpus/flores200/devtest/kan_Knda.txt
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokaudit import TOKENIZERS, Encoder, graphemes, load_encoder  # noqa: E402


def get_encoder(spec: str) -> Encoder:
    if spec in TOKENIZERS:
        return load_encoder(spec)
    if spec.startswith("tiktoken:"):
        import tiktoken

        enc = tiktoken.get_encoding(spec.split(":", 1)[1])
        return Encoder(spec, lambda s: enc.encode(s, disallowed_special=()))
    if spec.startswith("hf:"):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(spec[3:])
        return Encoder(spec, lambda s: tok.encode(s, add_special_tokens=False), tok.unk_token_id)
    raise SystemExit(f"unknown tokenizer {spec!r}; known: {', '.join(TOKENIZERS)}, tiktoken:<enc>, hf:<repo>")


def prepare(line: str, *, nfc=False, lowercase=False) -> str:
    line = line.strip()
    if nfc:
        line = unicodedata.normalize("NFC", line)
    if lowercase:
        line = line.lower()
    return line


def count_words(line: str, split_space=False) -> int:
    return len(line.split(" ")) if split_space else len(line.split())


def stats(lines, enc: Encoder, *, split_space=False):
    t = w = g = c = b = 0
    for s in lines:
        t += len(enc.encode(s))
        w += count_words(s, split_space)
        g += graphemes(s)
        c += len(s)
        b += len(s.encode("utf-8"))
    return {"lines": len(lines), "tokens": t, "words": w, "graphemes": g, "codepoints": c, "bytes": b}


def read_lines(path: str, **kw):
    # utf-8-sig: a BOM (written by e.g. Windows PowerShell 5.1) is not stripped by
    # str.strip() and costs gpt2 3 extra tokens on line 1. v0 used plain "utf-8".
    with open(path, encoding="utf-8-sig") as f:
        lines = [prepare(raw, **kw) for raw in f]
    return [ln for ln in lines if ln]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", action="append", default=[], metavar="LANG=PATH")
    ap.add_argument("--text", action="append", default=[], metavar="LANG=STRING", help="ad-hoc text instead of a file")
    ap.add_argument("--tokenizer", default="gpt2")
    ap.add_argument("--parallel", action="store_true", help="corpora are line-aligned translations: report parity")
    ap.add_argument("--nfc", action="store_true", help="apply NFC (default: tokenize text as stored)")
    ap.add_argument("--v0-lowercase", action="store_true", help="reproduce v0's .lower() (ablation only)")
    ap.add_argument("--v0-split-space", action="store_true", help="reproduce v0's split(' ') (ablation only)")
    args = ap.parse_args(argv)
    if not args.corpus and not args.text:
        ap.error("give at least one --corpus or --text")

    enc = get_encoder(args.tokenizer)
    kw = {"nfc": args.nfc, "lowercase": args.v0_lowercase}
    data = {}
    for spec in args.corpus:
        lang, path = spec.split("=", 1)
        data[lang] = read_lines(path, **kw)
    for spec in args.text:
        lang, text = spec.split("=", 1)
        data[lang] = [prepare(text, **kw)]

    res = {lang: stats(lines, enc, split_space=args.v0_split_space) for lang, lines in data.items()}
    print(f"tokenizer: {args.tokenizer}")
    hdr = f"{'lang':<10}{'lines':>6}{'tokens':>9}{'tok/line':>10}{'tok/word':>10}{'tok/graph':>11}{'tok/cp':>8}{'tok/byte':>10}"
    print(hdr)
    print("-" * len(hdr))
    for lang, r in res.items():
        print(f"{lang:<10}{r['lines']:>6}{r['tokens']:>9}{r['tokens'] / r['lines']:>10.2f}{r['tokens'] / r['words']:>10.3f}"
              f"{r['tokens'] / r['graphemes']:>11.3f}{r['tokens'] / r['codepoints']:>8.3f}{r['tokens'] / r['bytes']:>10.3f}")

    langs = list(res)
    if args.parallel and len(langs) >= 2:
        n = {res[l]["lines"] for l in langs}
        if len(n) != 1:
            raise SystemExit(f"--parallel requires equal line counts, got { {l: res[l]['lines'] for l in langs} }")
        base = langs[0]
        print(f"\nparity vs {base} (tokens to express the same content; the routing/cost number):")
        for lang in langs[1:]:
            print(f"  {lang}: {res[lang]['tokens'] / res[base]['tokens']:.3f}x")
    elif len(langs) >= 2:
        print("\n(no parity printed: pass --parallel only if the inputs are line-aligned translations)")
    return res


if __name__ == "__main__":
    main()
