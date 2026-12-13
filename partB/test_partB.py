"""Independent re-derivations of the Part B headline numbers (hand arithmetic, not the
analysis.py code path), plus checks that analysis.py agrees.

    python -m pytest partB -q
"""
import csv
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis  # noqa: E402

ROWS = list(csv.DictReader(open(analysis.LOG, encoding="utf-8")))


def row(batch, prompt):
    return next(r for r in ROWS if int(r["batch_size"]) == batch and int(r["prompt_len"]) == prompt)


def test_kv_bytes_per_token_hand():
    assert 2 * 28 * 8 * 128 * 2 == 114_688 == analysis.kv_bytes_per_token()


def test_using_query_heads_would_be_3x_wrong():
    assert analysis.kv_bytes_per_token(kv_heads=24) == 3 * 114_688


def test_capacity_hand():
    pool = 24e9 * 0.92 - 4.2e9 * 2 - 1.6e9
    assert pool == pytest.approx(12.08e9)
    assert math.floor(pool / (4096 * 114_688)) == 25


def test_preemptions_match_capacity():
    for b in (32, 48):
        assert int(row(b, 3584)["preempted_seqs"]) == b - 25


def test_reported_tok_s_counts_prompt_tokens():
    for r in ROWS:
        total = (float(r["prompt_len"]) + float(r["gen_len"])) * float(r["num_requests"]) / float(r["wall_clock_s"])
        assert total == pytest.approx(float(r["reported_tok_s"]), rel=5e-4)


def test_goodput_batch24_two_ways():
    r = row(24, 3584)
    a = 24 * 512 / 61.16
    b = 1607.4 * 512 / 4096
    assert a == pytest.approx(200.9, abs=0.05)
    assert b == pytest.approx(200.9, abs=0.05)
    assert analysis.goodput({k: float(v) for k, v in r.items()}) == pytest.approx(a)


def test_counterfactual_fp8_kv_doubles_capacity():
    assert analysis.max_concurrent(bytes_per_elem=1) == pytest.approx(2 * analysis.max_concurrent())
