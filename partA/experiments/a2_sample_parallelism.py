#!/usr/bin/env python3
"""A2: are the v0 sample corpora parallel line-by-line, as REPORT_v0 assumes?

Two independent checks:
 1. Objective (no translation needed): English named entities / acronyms and whether
    any Devanagari transliteration of them occurs anywhere in the Hindi file.
 2. The auditor's line glosses (sample_alignment.tsv, a human judgement that should be
    confirmed by a native speaker), used to restrict to matched pairs and see how much
    the headline ratio depends on comparing different content.

    python partA/experiments/a2_sample_parallelism.py
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tokaudit import ROOT, load_encoder  # noqa: E402

ENG = (ROOT / "starter_kit_original/corpus_sample/eng_sample.txt").read_text("utf-8").splitlines()
HIN = (ROOT / "starter_kit_original/corpus_sample/hin_sample.txt").read_text("utf-8").splitlines()

# English entity -> common Devanagari spellings a parallel Hindi line would contain
ENTITIES = {
    "Bengaluru International Airport": ["हवाई अड्डा", "हवाईअड्डा", "एयरपोर्ट"],
    "March": ["मार्च"],
    "Quarterly Review": ["तिमाही", "समीक्षा"],
    "Thursday": ["गुरुवार", "बृहस्पतिवार"],
    "MG Road": ["एमजी", "रोड"],
    "NASA": ["नासा"],
    "ISRO": ["इसरो"],
    "GPU": ["जीपीयू"],
    "coffee": ["कॉफ़ी", "कॉफी"],
}


def main():
    hin_text = "\n".join(HIN)
    entity_check = {e: any(v in hin_text for v in variants) for e, variants in ENTITIES.items()}

    rows = list(csv.DictReader(open(Path(__file__).with_name("sample_alignment.tsv"), encoding="utf-8"), delimiter="\t"))
    pairs = [(int(r["hin_line"]), int(r["best_eng_match_line"])) for r in rows if r["best_eng_match_line"] != "-"]
    same_position = sum(1 for h, e in pairs if h == e)

    out = {"n_eng": len(ENG), "n_hin": len(HIN), "entity_found_in_hindi": entity_check,
           "matched_pairs_any_position": len(pairs), "matched_pairs_same_line": same_position, "tokenizers": {}}
    for name in ("gpt2", "xlmr"):
        enc = load_encoder(name).encode
        t_eng = [len(enc(s)) for s in ENG]
        t_hin = [len(enc(s)) for s in HIN]
        m_eng = sum(t_eng[e - 1] for _, e in pairs)
        m_hin = sum(t_hin[h - 1] for h, _ in pairs)
        out["tokenizers"][name] = {
            "all_lines_tokens_eng": sum(t_eng), "all_lines_tokens_hin": sum(t_hin),
            "all_lines_hin_over_eng_tokens": sum(t_hin) / sum(t_eng),
            "matched_pairs_tokens_eng": m_eng, "matched_pairs_tokens_hin": m_hin,
            "matched_pairs_hin_over_eng_tokens": m_hin / m_eng,
        }
    (ROOT / "partA/results/a2_sample_parallelism.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
