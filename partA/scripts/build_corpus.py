#!/usr/bin/env python3
"""Build the Part A evaluation corpus from the official FLORES-200 release.

Standard library only, so it can run under `python -I` (isolated mode) against the
downloaded, untrusted archive. It never extracts the archive to disk; it reads members
in memory and writes only the plain-text files we need.

    python -I partA/scripts/build_corpus.py partA/corpus/raw/flores200_dataset.tar.gz partA/corpus

Download (not done by this script, so the network step is explicit):
    https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
    expected sha256 = EXPECTED_SHA256 below (checked; the build aborts on mismatch)

Preprocessing policy (deliberately minimal):
  * The trailing "\n" is removed and leading/trailing ASCII spaces are trimmed (counted
    per language in the manifest). No Unicode normalization, no case folding, no collapsing
    of internal whitespace: we tokenize text in the form a user would send it. Whether
    lines are already NFC is *measured* and recorded in the manifest instead.
  * Nothing is dropped. The build fails loudly if any language has a different line count
    (alignment broken), an empty line, or other edge whitespace (tabs, NBSP, CR).
"""
import collections
import hashlib
import json
import sys
import tarfile
import unicodedata
from pathlib import Path

EXPECTED_SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
SOURCE_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
LICENSE = "CC-BY-SA 4.0 (https://github.com/facebookresearch/flores README, 'Licenses')"

# FLORES-200 codes: ISO 639-3 + ISO 15924 script.
LANGS = {
    "eng_Latn": "English",
    "hin_Deva": "Hindi",
    "mar_Deva": "Marathi",
    "ben_Beng": "Bengali",
    "kan_Knda": "Kannada (Dravidian)",
    "tam_Taml": "Tamil (Dravidian)",
    "tel_Telu": "Telugu (Dravidian)",
    "mal_Mlym": "Malayalam (Dravidian)",
}
SPLITS = {"devtest": "devtest", "dev": "dev"}  # devtest = primary, dev = replication


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main(tar_path: str, out_dir: str) -> None:
    raw = Path(tar_path).read_bytes()
    digest = sha256_bytes(raw)
    if digest != EXPECTED_SHA256:
        sys.exit(f"sha256 mismatch: got {digest}, expected {EXPECTED_SHA256}")

    out = Path(out_dir) / "flores200"
    manifest = {
        "source_url": SOURCE_URL,
        "archive_sha256": digest,
        "license": LICENSE,
        "preprocessing": "strip trailing newline only; no normalization; no filtering",
        "splits": {},
    }
    with tarfile.open(tar_path) as tar:
        for split, ext in SPLITS.items():
            meta_lines = tar.extractfile(f"./flores200_dataset/metadata_{split}.tsv").read().decode("utf-8").splitlines()
            header, meta_rows = meta_lines[0].split("\t"), [r.split("\t") for r in meta_lines[1:]]
            domains = collections.Counter(r[header.index("domain")] for r in meta_rows)
            split_info = {"n_metadata_rows": len(meta_rows), "domains": dict(domains), "languages": {}}
            counts = set()
            for code, name in LANGS.items():
                data = tar.extractfile(f"./flores200_dataset/{split}/{code}.{ext}").read()
                text = data.decode("utf-8")  # strict: fails on invalid UTF-8
                if text.startswith("﻿"):
                    sys.exit(f"{code}.{ext}: unexpected BOM")
                lines = text.split("\n")
                if lines and lines[-1] == "":
                    lines = lines[:-1]
                # Measured on first build: several Indic files carry stray leading/trailing
                # ASCII spaces (e.g. 184/1012 mar_Deva devtest lines, 0 in eng_Latn). They
                # are translation-tooling artifacts that would add language-dependent
                # whitespace tokens, so edges are trimmed and the count is recorded.
                trimmed = sum(1 for ln in lines if ln != ln.strip(" "))
                lines = [ln.strip(" ") for ln in lines]
                for i, ln in enumerate(lines):
                    if not ln or ln != ln.strip() or "\r" in ln:
                        sys.exit(f"{code}.{ext} line {i+1}: empty / non-space edge whitespace / CR")
                internal_multispace = sum(1 for ln in lines if "  " in ln)
                counts.add(len(lines))
                not_nfc = sum(1 for ln in lines if unicodedata.normalize("NFC", ln) != ln)
                dup = len(lines) - len(set(lines))
                dest = out / split / f"{code}.txt"
                dest.parent.mkdir(parents=True, exist_ok=True)
                payload = ("\n".join(lines) + "\n").encode("utf-8")
                dest.write_bytes(payload)
                split_info["languages"][code] = {
                    "name": name,
                    "n_lines": len(lines),
                    "sha256": sha256_bytes(payload),
                    "lines_edge_space_trimmed": trimmed,
                    "lines_with_internal_double_space_kept": internal_multispace,
                    "lines_not_NFC": not_nfc,
                    "duplicate_lines": dup,
                }
            if len(counts) != 1 or counts != {len(meta_rows)}:
                sys.exit(f"{split}: alignment broken, line counts {counts} vs metadata {len(meta_rows)}")
            # contamination check is filled in after both splits are written
            manifest["splits"][split] = split_info

    # dev/devtest overlap (exact line match), per language
    overlap = {}
    for code in LANGS:
        a = set((out / "dev" / f"{code}.txt").read_text("utf-8").splitlines())
        b = set((out / "devtest" / f"{code}.txt").read_text("utf-8").splitlines())
        overlap[code] = len(a & b)
    manifest["dev_devtest_exact_overlap"] = overlap

    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
