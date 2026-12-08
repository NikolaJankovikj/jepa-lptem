"""Step 17 Part C: does the LoRA encoder's better reading buy better growth forecasts?

The RQ1 setting unchanged (context 8 -> +1..+24, test physics windows, Gate-1
per-frame split): per cache, its own ridge readout on the frame-averaged state, then
persistence / context mean / candidate A forecasts read as mean radius. The frozen
run reproduces ``experiments/pooled-forecast/``. Windows are matched across the two
caches, so every difference is paired, with clip-bootstrap CIs.

C-rule: frozen - LoRA mean-radius MAE of candidate A at +24, CI above 0 on diffusion
and reaction.

    uv run python scripts/lora_forecast_pooled.py --features data/features \
        --gate1 experiments/gate1-perframe --out experiments/lora-forecast
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from causal_long_pooled import gain, radius_forecasts
from pooled_forecast import exponents
from pooled_gate1 import CTX, HORIZON, JUDGED, load_context

POOLED = {
    "frozen": "dynamics-v1-perframe-pooled.npz",
    "lora": "dynamics-v1-lora100-pooled.npz",
}
SHOWN = (1, 10, 24)


def load_run(pooled: Path, gate1: Path) -> dict:
    """Errors, exponents and fit stats of one cache on its test physics windows."""
    z, ctx = load_context(pooled, gate1)
    radius, truth, fit_stats = radius_forecasts(z, ctx, CTX, HORIZON)
    test = ctx["split"]["test"][ctx["physics"][ctx["split"]["test"]]]
    meta = ctx["meta"]
    return {
        "fit": fit_stats,
        "keys": [(meta[i]["clip"], meta[i]["start"]) for i in test],
        "process": np.array([meta[i]["process"] for i in test]),
        "errors": {m: np.abs(r - truth)[test] for m, r in radius.items()},
        "exponents": {m: exponents(r, meta, test, CTX) for m, r in radius.items()},
    }


def run_table(e: dict, rows: np.ndarray, c: np.ndarray) -> dict:
    """One cache's MAE per method and horizon, and its linear gain over
    persistence at +24."""
    return {
        "mae_px": {
            m: {f"+{h}": float(v[rows, h - 1].mean()) for h in SHOWN}
            for m, v in e.items()
        },
        "linear_gain_over_persistence_at_24": gain(
            e["persistence"][rows, -1] - e["linear"][rows, -1], c
        ),
    }


def process_result(runs: dict, rows: np.ndarray, clips: np.ndarray) -> dict:
    """Per-cache tables and the paired frozen - LoRA differences (positive = LoRA
    better)."""
    c = clips[rows]
    f, lo = runs["frozen"]["errors"], runs["lora"]["errors"]
    return {
        "n_windows": len(rows),
        "n_clips": len(set(c)),
        "runs": {n: run_table(r["errors"], rows, c) for n, r in runs.items()},
        "frozen_minus_lora_linear_at_24": gain(
            f["linear"][rows, -1] - lo["linear"][rows, -1], c
        ),
        "frozen_minus_lora_reading_error": gain(
            f["floor"][rows].mean(1) - lo["floor"][rows].mean(1), c
        ),
    }


def report(features: Path, gate1: Path) -> dict:
    runs = {n: load_run(features / f, gate1) for n, f in POOLED.items()}
    if runs["frozen"]["keys"] != runs["lora"]["keys"]:
        msg = "the two caches have different test windows"
        raise SystemExit(msg)
    clips = np.array([k[0] for k in runs["frozen"]["keys"]])
    process = runs["frozen"]["process"]
    results = {
        p: process_result(runs, np.flatnonzero(process == p), clips) for p in JUDGED
    }
    return {
        "fit": {n: r["fit"] for n, r in runs.items()},
        "processes": results,
        "exponents": {n: r["exponents"] for n, r in runs.items()},
        "c_rule_pass": all(
            r["frozen_minus_lora_linear_at_24"]["ci"][0] > 0 for r in results.values()
        ),
    }


def fmt(d: dict) -> str:
    return f"{d['value']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"


def print_process(p: str, r: dict) -> None:
    print(
        f"\n{p} ({r['n_windows']} windows, {r['n_clips']} clips), mean-radius MAE px "
        + " ".join(f"+{h}" for h in SHOWN)
    )
    for run, t in r["runs"].items():
        for m, by_h in t["mae_px"].items():
            print(f"  {run:7s} {m:12s}" + "".join(f"{v:7.2f}" for v in by_h.values()))
        print(
            f"  {run} linear gain over persistence at +24: {fmt(t['linear_gain_over_persistence_at_24'])} px"
        )
    print(
        f"  frozen - LoRA, linear at +24: {fmt(r['frozen_minus_lora_linear_at_24'])} px"
    )
    print(
        f"  frozen - LoRA, reading error: {fmt(r['frozen_minus_lora_reading_error'])} px"
    )


def print_summary(out: dict) -> None:
    for n, f in out["fit"].items():
        print(
            f"{n:7s} readout radius R² (test physics) {f['readout_r2_radius_test_physics']:.3f}"
        )
    for p, r in out["processes"].items():
        print_process(p, r)
    print(
        "\nlinear exponent over +1..+24 (true diffusion 0.333, reaction 0.500, static 0)"
    )
    for n, e in out["exponents"].items():
        print(
            f"  {n:7s} "
            + "  ".join(
                f"{p} {e['linear'][p]['median']:+.3f}"
                for p in ("diffusion", "reaction", "static")
            )
        )
    print(f"\nC-rule: {'PASS' if out['c_rule_pass'] else 'FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--features", required=True, type=Path, help="dir with both pooled files"
    )
    ap.add_argument(
        "--gate1", required=True, type=Path, help="metrics.json with the split"
    )
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = report(args.features, args.gate1)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pooled.json").write_text(json.dumps(out, indent=1))
    print_summary(out)
    print(f"\nwrote {args.out / 'pooled.json'}")


if __name__ == "__main__":
    main()
