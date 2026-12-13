"""Checks for partC/arithmetic.py: hand re-derivations of the SFT scenarios, the
gate decision procedure at its boundaries, and the reviewer ledger.

    python -m pytest partC -q
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arithmetic as A  # noqa: E402


def test_full_six_tokens_hand():
    # 2000 pairs x 600 eng-eq tokens x sum of the six parities
    s = A.sft_scenario(A.PARITY)
    assert s["train_tokens"] == pytest.approx(2000 * 600 * (2.52 + 2.80 + 5.76 + 8.86 + 7.65 + 8.29))
    assert s["train_tokens"] == pytest.approx(43.056e6)


def test_fallback_hi_kn_is_not_the_six_language_number():
    s = A.sft_scenario(("hin", "kan"))
    assert s["pairs"] == 4000
    assert s["train_tokens"] == pytest.approx(2000 * 600 * (2.52 + 8.86))      # 13.656M
    assert s["train_gpu_h_per_epoch"] == pytest.approx(6 * 4.2e9 * 13.656e6 / (312e12 * 0.4) / 3600)
    assert s["train_gpu_h_per_epoch"] < 0.8


def test_filtering_yield_scales_generation_not_training():
    a, b = A.sft_scenario(("hin", "kan"), 1.0), A.sft_scenario(("hin", "kan"), 0.2)
    assert b["train_tokens"] == a["train_tokens"]
    assert b["gen_tokens"] == pytest.approx(2000 * 300 * (2.52 + 8.86) * (1 + 5))   # source once + 5 candidates


@pytest.mark.parametrize("win,err,want", [
    (0.549, 0.00, "KILL"), (0.55, 0.00, "GRAY"), (0.699, 0.00, "GRAY"), (0.70, 0.00, "PASS"),
    (0.80, 0.031, "GRAY"), (0.80, 0.05, "GRAY"), (0.80, 0.051, "KILL"), (0.60, 0.04, "GRAY"),
])
def test_day5_gate_has_no_undefined_region(win, err, want):
    assert A.gate(win, err, "day5") == want


@pytest.mark.parametrize("win,err,want", [
    (0.70, 0.03, "SHIP"), (0.69, 0.00, "NO_SHIP"), (0.62, 0.01, "NO_SHIP"), (0.90, 0.031, "NO_SHIP"),
])
def test_final_gate_has_no_gray_zone(win, err, want):
    assert A.gate(win, err, "final") == want


def test_ship_bar_implies_lower_bound_above_60():
    assert 0.70 - A.ci_halfwidth(0.70, 200) > 0.60


def test_reviewer_ledger_fits_budget_in_worst_case():
    for k in (0, 1, 2):
        _, _, hours = A.reviewer_ledger(k)
        assert hours <= A.REVIEW_HOURS
    assert A.reviewer_ledger(2)[2] == pytest.approx(30.0)
