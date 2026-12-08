"""Step 16 B-secondary, prediction 3: the pooled linear forecaster (candidate A) on
causal-64 vs per-frame, latent frames 31-48 (context 31-38 -> +1..+10).

Per cache: a P1 ridge readout on the frame-averaged state (train clips, lambda on
val), then persistence / context mean / candidate A forecasts of the pooled state,
read as mean radius. Test physics, diffusion and reaction, one window per clip, so a
clip bootstrap of per-window errors is paired across the two caches.

    uv run python scripts/causal_long_pooled.py --runs experiments/causal-long \
        --pooled data/features
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from gate2_followup import bootstrap_ci
from pooled_forecast import held_forecasts, linear_candidate, read_z
from pooled_gate1 import JUDGED, RADIUS, Readout, load_context, r_squared

RUNS = ("causal64", "perframe")
CTX, HORIZON = 8, 10
SHOWN = (1, 5, 10)


def fit_readout(x: np.ndarray, ctx: dict) -> tuple[Readout, dict]:
    """P1's ridge readout on this cache, and its test-physics mean-radius R²."""
    split = ctx["split"]
    readout = Readout()
    readout.fit(x, ctx["targets"], split["train"], split["val"])
    test = split["test"][ctx["physics"][split["test"]]]
    r2 = r_squared(readout.predict(x[test])[..., RADIUS], ctx["targets"][test][..., RADIUS])
    return readout, {"readout_lambda": readout.lam, "readout_r2_radius_test_physics": r2}


def radius_forecasts(
    pooled, ctx: dict, ctx_len: int = CTX, horizon: int = HORIZON
) -> tuple[dict, np.ndarray, dict]:
    """Read mean radius ``(W, horizon)`` per method (persistence, ctxmean, floor,
    linear) from frames ``0 .. ctx_len + horizon`` of each window, the truth, and
    the fit stats."""
    x = pooled["mean"].astype(np.float32)
    readout, fit_stats = fit_readout(x, ctx)
    z = ((x - readout.x_mu) / readout.x_sd)[:, : ctx_len + horizon]
    forecasts = held_forecasts(z, horizon)
    forecasts["linear"], linear_fit = linear_candidate(z, ctx["split"], horizon)
    truth = ctx["targets"][:, ctx_len : ctx_len + horizon, RADIUS]
    radius = {m: read_z(readout, f)[..., RADIUS] for m, f in forecasts.items()}
    return radius, truth, fit_stats | {"linear_lambda": linear_fit["lambda"]}


def radius_errors(pooled, ctx: dict) -> tuple[dict, dict]:
    """Per window, per method: |read mean radius - truth| at +1..+10 ``(W, 10)``."""
    radius, truth, fit_stats = radius_forecasts(pooled, ctx)
    return {m: np.abs(r - truth) for m, r in radius.items()}, fit_stats


def load_run(pooled: Path, probes: Path) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    z, ctx = load_context(pooled, probes)
    errors, fit_stats = radius_errors(z, ctx)
    clips = np.array([m["clip"] for m in ctx["meta"]])
    process = np.array([m["process"] for m in ctx["meta"]])
    test = ctx["split"]["test"][ctx["physics"][ctx["split"]["test"]]]
    keep = test[np.argsort(clips[test])]
    return {m: e[keep] for m, e in errors.items()}, fit_stats, clips[keep], process[keep]


def gain(values: np.ndarray, clips: np.ndarray) -> dict:
    return {"value": float(values.mean()), "ci": bootstrap_ci(values, clips)}


def process_result(errs: dict, clips: np.ndarray, rows: np.ndarray) -> dict:
    """MAE table, each cache's linear gain over its better held baseline at +10,
    and per-frame linear MAE minus causal-64's (positive = causal-64 better)."""
    c = clips[rows]
    out = {"n_clips": len(rows), "mae_px": {}, "linear_gain_over_held_at_10": {}}
    for run, e in errs.items():
        out["mae_px"][run] = {
            m: {f"+{h}": float(v[rows, h - 1].mean()) for h in SHOWN}
            for m, v in e.items()
        }
        ref = min(("persistence", "ctxmean"), key=lambda m: e[m][rows, -1].mean())
        out["linear_gain_over_held_at_10"][run] = {
            "reference": ref,
            **gain(e[ref][rows, -1] - e["linear"][rows, -1], c),
        }
    diff = errs["perframe"]["linear"][rows, -1] - errs["causal64"]["linear"][rows, -1]
    out["perframe_minus_causal64_linear_at_10"] = gain(diff, c)
    reading = errs["perframe"]["floor"][rows].mean(1) - errs["causal64"]["floor"][
        rows
    ].mean(1)
    out["perframe_minus_causal64_reading_error"] = gain(reading, c)
    return out


def report(runs_dir: Path, pooled_dir: Path) -> dict:
    loaded = {
        n: load_run(
            pooled_dir / f"dynamics-v1-{n}-31-pooled.npz", runs_dir / f"probes-{n}"
        )
        for n in RUNS
    }
    _, _, clips, process = loaded["causal64"]
    clips_p = loaded["perframe"][2]
    if not np.array_equal(clips, clips_p):
        msg = "the two caches have different test clips"
        raise SystemExit(msg)
    errs = {n: v[0] for n, v in loaded.items()}
    return {
        "fit": {n: v[1] for n, v in loaded.items()},
        "processes": {
            p: process_result(errs, clips, np.flatnonzero(process == p)) for p in JUDGED
        },
    }


def fmt(d: dict) -> str:
    return f"{d['value']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"


def print_summary(out: dict) -> None:
    for n, f in out["fit"].items():
        print(f"{n:9s} readout radius R² (test physics) {f['readout_r2_radius_test_physics']:.3f}")
    for p, r in out["processes"].items():
        print_process(p, r)


def print_process(p: str, r: dict) -> None:
    print(f"\n{p} ({r['n_clips']} clips), mean-radius MAE px " + " ".join(f"+{h}" for h in SHOWN))
    for run, table in r["mae_px"].items():
        for m, by_h in table.items():
            print(f"  {run:9s} {m:12s}" + "".join(f"{v:7.2f}" for v in by_h.values()))
    for run, g in r["linear_gain_over_held_at_10"].items():
        print(f"  {run} linear gain over {g['reference']} at +10: {fmt(g)} px")
    for key, label in (("linear_at_10", "linear at +10"), ("reading_error", "reading error")):
        print(f"  per-frame - causal-64, {label}: {fmt(r['perframe_minus_causal64_' + key])} px")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument(
        "--pooled",
        required=True,
        type=Path,
        help="dir of dynamics-v1-<run>-31-pooled.npz",
    )
    args = ap.parse_args()
    out = report(args.runs, args.pooled)
    (args.runs / "pooled.json").write_text(json.dumps(out, indent=1))
    print_summary(out)
    print(f"\nwrote {args.runs / 'pooled.json'}")


if __name__ == "__main__":
    main()
