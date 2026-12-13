#!/usr/bin/env python3
"""Part B: capacity reconciliation, computed only from bench/model_spec.md values and
bench/bench_log.csv. Standard library only.

    python partB/analysis.py            # prints everything, writes partB/results/*

Every constant below is copied from model_spec.md, except where marked ASSUMPTION.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "starter_kit_original" / "bench" / "bench_log.csv"
OUT = ROOT / "partB" / "results"

# ---- model_spec.md ----
LAYERS, KV_HEADS, HEAD_DIM = 28, 8, 128
BYTES_PER_ELEM = 2              # fp16 KV cache
PARAMS = 4.2e9
WEIGHT_BYTES_PER_PARAM = 2      # fp16 weights
GPU_BYTES = 24e9                # "24 GB"; decimal GB. The GiB reading is tested and rejected below.
GPU_MEM_UTIL = 0.92
OVERHEAD_BYTES = 1.6e9          # "non-KV runtime overhead ... assume ~1.6 GB"
PEAK_BW = 300e9                 # bytes/s
MAX_MODEL_LEN = 4096


def kv_bytes_per_token(layers=LAYERS, kv_heads=KV_HEADS, head_dim=HEAD_DIM, bytes_per_elem=BYTES_PER_ELEM):
    # 2 tensors (K and V) x layers x kv_heads x head_dim x bytes/elem  -> bytes per token
    return 2 * layers * kv_heads * head_dim * bytes_per_elem


def kv_pool_bytes(gpu_bytes=GPU_BYTES, util=GPU_MEM_UTIL, overhead=OVERHEAD_BYTES):
    weights = PARAMS * WEIGHT_BYTES_PER_PARAM
    return gpu_bytes * util - weights - overhead


def max_concurrent(seq_len=MAX_MODEL_LEN, **kw):
    pool = kv_pool_bytes(**{k: v for k, v in kw.items() if k in ("gpu_bytes", "util", "overhead")})
    per_seq = seq_len * kv_bytes_per_token(**{k: v for k, v in kw.items() if k in ("layers", "kv_heads", "head_dim", "bytes_per_elem")})
    return pool / per_seq


def load_log():
    with open(LOG, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            r[k] = float(r[k])
    return rows


def goodput(r):
    """Method A: generated tokens / wall clock."""
    return r["gen_len"] * r["num_requests"] / r["wall_clock_s"]


def goodput_from_counter(r):
    """Method B: rescale the harness counter, which counts prompt+generated tokens."""
    return r["reported_tok_s"] * r["gen_len"] / (r["prompt_len"] + r["gen_len"])


def main():
    rows = load_log()
    res = {}
    bpt = kv_bytes_per_token()
    pool = kv_pool_bytes()
    seq_bytes = MAX_MODEL_LEN * bpt
    cap = pool / seq_bytes
    res["B1"] = {
        "kv_bytes_per_token": bpt, "kv_KiB_per_token": bpt / 1024,
        "kv_bytes_per_4096_seq": seq_bytes, "kv_MiB_per_4096_seq": seq_bytes / 2**20,
        "weights_bytes": PARAMS * WEIGHT_BYTES_PER_PARAM, "kv_pool_bytes": pool,
        "max_concurrent_4096_theoretical": cap, "max_concurrent_4096_whole": math.floor(cap),
        "alt_GiB_reading_max_concurrent": max_concurrent(gpu_bytes=24 * 2**30),
        "no_util_cap_max_concurrent": max_concurrent(util=1.0),
    }

    # Reconcile with the log: implied capacity from kv_cache_util of unsaturated rows.
    def row_capacity(r):  # whole sequences of THIS row's final length that fit in the pool
        return math.floor(pool / ((r["prompt_len"] + r["gen_len"]) * bpt))

    recon = []
    for r in rows:
        seq_tokens = r["prompt_len"] + r["gen_len"]
        pred_full = min(r["batch_size"], row_capacity(r)) * seq_tokens * bpt / pool
        lo = r["kv_cache_util"] - 0.005  # log is rounded to 2 dp
        hi = r["kv_cache_util"] + 0.005
        rec = {"batch": int(r["batch_size"]), "prompt": int(r["prompt_len"]), "logged_util": r["kv_cache_util"],
               "predicted_util": round(pred_full, 4), "within_rounding": lo <= pred_full < hi,
               "logged_preempted": int(r["preempted_seqs"]),
               "row_capacity_seqs": row_capacity(r),
               "predicted_preempted": max(0, int(r["batch_size"]) - row_capacity(r))}
        if r["preempted_seqs"] == 0 and r["prompt_len"] == 3584 and r["batch_size"] >= 8:
            rec["implied_capacity_seqs_range"] = [r["batch_size"] / hi * seq_tokens / MAX_MODEL_LEN,
                                                  r["batch_size"] / lo * seq_tokens / MAX_MODEL_LEN]
        recon.append(rec)
    res["B1_log_check"] = recon
    gib_cap = res["B1"]["alt_GiB_reading_max_concurrent"]
    res["B1_GiB_reading_predicts_util_at_b24"] = 24 / gib_cap

    # B3: what reported_tok_s actually is, and honest goodput.
    b3 = []
    for r in rows:
        total_tok_rate = (r["prompt_len"] + r["gen_len"]) * r["num_requests"] / r["wall_clock_s"]
        b3.append({"batch": int(r["batch_size"]), "prompt": int(r["prompt_len"]), "gen": int(r["gen_len"]),
                   "reported_tok_s": r["reported_tok_s"],
                   "(prompt+gen)*N/wall": round(total_tok_rate, 1),
                   "rel_err_pct": round(100 * (total_tok_rate - r["reported_tok_s"]) / r["reported_tok_s"], 3),
                   "gen*N/wall (goodput A)": round(goodput(r), 1),
                   "reported*gen/(prompt+gen) (goodput B)": round(goodput_from_counter(r), 1),
                   "req_per_s": round(r["num_requests"] / r["wall_clock_s"], 3)})
    res["B3_table"] = b3
    r24 = next(r for r in rows if r["prompt_len"] == 3584 and r["batch_size"] == 24)
    r48 = next(r for r in rows if r["prompt_len"] == 3584 and r["batch_size"] == 48)
    res["B3_batch24"] = {
        "row": r24, "goodput_A_gen_over_wall": goodput(r24), "goodput_B_counter_rescaled": goodput_from_counter(r24),
        "cross_check_C_latency_model_wall_s": r24["num_requests"] * r24["ttft_ms_p50"] / 1e3 + (r24["gen_len"] - 1) * r24["itl_ms_p50"] / 1e3,
        "decode_phase_rate_batch_over_itl": r24["batch_size"] / (r24["itl_ms_p50"] / 1e3),
        "prompt_share_of_reported": r24["prompt_len"] / (r24["prompt_len"] + r24["gen_len"]),
    }
    res["B3_batch48"] = {"reported_tok_s": r48["reported_tok_s"], "goodput": goodput(r48), "v0_claim": 3200}

    # B2: decode bandwidth model and the long-context cliff.
    bw = []
    for r in rows:
        avg_ctx = r["prompt_len"] + r["gen_len"] / 2
        # weights are read once per decode step; each resident sequence's KV is read once per step
        bytes_per_step = PARAMS * WEIGHT_BYTES_PER_PARAM + min(r["batch_size"], row_capacity(r)) * avg_ctx * bpt
        bw.append({"batch": int(r["batch_size"]), "prompt": int(r["prompt_len"]), "itl_ms": r["itl_ms_p50"],
                   "GB_read_per_step": round(bytes_per_step / 1e9, 2),
                   "ideal_itl_ms_at_peak_bw": round(bytes_per_step / PEAK_BW * 1e3, 1),
                   "effective_GB_s": round(bytes_per_step / (r["itl_ms_p50"] / 1e3) / 1e9, 1),
                   "wall_model_N*ttft+(gen-1)*itl_s": round(r["num_requests"] * r["ttft_ms_p50"] / 1e3 + (r["gen_len"] - 1) * r["itl_ms_p50"] / 1e3, 2),
                   "wall_s": r["wall_clock_s"]})
    res["B2_bandwidth_model"] = bw

    long = {int(r["batch_size"]): r for r in rows if r["prompt_len"] == 3584}

    def wall_interp(n):  # piecewise-linear interpolation over unsaturated measured long rows
        xs = [4, 8, 16, 24]
        if n <= 4:
            return long[4]["wall_clock_s"]
        for a, b in zip(xs, xs[1:]):
            if a <= n <= b:
                return long[a]["wall_clock_s"] + (long[b]["wall_clock_s"] - long[a]["wall_clock_s"]) * (n - a) / (b - a)
        a, b = 16, 24  # extrapolate one step past 24 using the last segment
        return long[b]["wall_clock_s"] + (long[b]["wall_clock_s"] - long[a]["wall_clock_s"]) * (n - b) / (b - a)

    c = math.floor(cap)
    res["B2_two_wave_model"] = {
        f"batch{n}": {"waves": [c, n - c], "predicted_wall_s": wall_interp(c) + wall_interp(n - c),
                      "measured_wall_s": long[n]["wall_clock_s"]} for n in (32, 48)}
    fix_wall_48 = 2 * long[24]["wall_clock_s"]
    res["B2_fix_max_num_seqs_24"] = {
        "batch48_predicted_wall_s": fix_wall_48, "batch48_predicted_goodput": 48 * 512 / fix_wall_48,
        "batch48_measured_goodput": goodput(long[48]),
        "goodput_change_pct": 100 * (48 * 512 / fix_wall_48 - goodput(long[48])) / goodput(long[48]),
        "batch32_predicted_wall_s": long[24]["wall_clock_s"] + long[8]["wall_clock_s"],
        "batch32_measured_wall_s": long[32]["wall_clock_s"],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "partB_results.json").write_text(json.dumps(res, indent=2), "utf-8")
    for k in ("B1_log_check", "B3_table", "B2_bandwidth_model"):
        with open(OUT / f"{k}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res[k][0]))
            w.writeheader()
            w.writerows({kk: v for kk, v in d.items() if kk in res[k][0]} for d in res[k])
    json.dump(res, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
