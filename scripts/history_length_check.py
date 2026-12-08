"""Step 17 side check: is Step 16's pooled gain the history or the encoder's view?

Step 16's linear forecaster on causal-64 beat per-frame at +10 (latent frames 39-48),
and its context reaches back to frame 0 while per-frame's 8 latents start at frame
62. Here the per-frame pooled state alone gets longer histories: each clip's two
windows stitched into 50 latent frames (``longer_context.stitch``), the same
forecast frames 39-48, contexts 8 / 16 / 24 / 32 / 39 latents (39 = from frame 0).
One readout for all contexts; candidate A refit per context. Report only, no rule.

    uv run python scripts/history_length_check.py \
        --pooled data/features/dynamics-v1-perframe-pooled.npz \
        --gate1 experiments/gate1-perframe --out experiments/causal-long/history.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from causal_long_pooled import fit_readout, gain
from longer_context import stitch
from pooled_forecast import linear_candidate, read_z
from pooled_gate1 import JUDGED, RADIUS, load_context, split_windows

FIRST_FORECAST, HORIZON = 39, 10
CONTEXTS = (8, 16, 24, 32, 39)
BASE = CONTEXTS[0]  # Step 16's context, the reference for every gain
CAUSAL64_AT_10 = {"diffusion": 0.66, "reaction": 1.30}  # Step 16, pooled.json


def stitched_context(pooled: Path, gate1: Path) -> tuple[np.ndarray, dict]:
    z, ctx = load_context(pooled, gate1)
    x, targets, meta = stitch(z["mean"].astype(np.float32), ctx["targets"], ctx["meta"])
    return x, {
        "targets": targets,
        "split": split_windows(meta, gate1),
        "meta": meta,
        "physics": np.array([m["stratum"] == "physics" for m in meta]),
    }


def errors_at_10(x: np.ndarray, ctx: dict) -> dict:
    """Per context length: |linear forecast's read radius - truth| at +10 per clip."""
    readout, _ = fit_readout(x, ctx)
    z = (x - readout.x_mu) / readout.x_sd
    truth = ctx["targets"][:, FIRST_FORECAST + HORIZON - 1, RADIUS]
    out = {}
    for n in CONTEXTS:
        snip = z[:, FIRST_FORECAST - n : FIRST_FORECAST + HORIZON]
        forecast, _ = linear_candidate(snip, ctx["split"], HORIZON)
        out[n] = np.abs(read_z(readout, forecast[:, -1])[:, RADIUS] - truth)
    return out


def report(x: np.ndarray, ctx: dict) -> dict:
    errs = errors_at_10(x, ctx)
    test = ctx["split"]["test"][ctx["physics"][ctx["split"]["test"]]]
    clips = np.array([m["clip"] for m in ctx["meta"]])
    process = np.array([m["process"] for m in ctx["meta"]])
    out = {}
    for p in JUDGED:
        rows = test[process[test] == p]
        out[p] = {
            "n_clips": len(rows),
            "mae_at_10_px": {n: float(e[rows].mean()) for n, e in errs.items()},
            "gain_over_context_8": {
                n: gain(errs[BASE][rows] - e[rows], clips[rows])
                for n, e in errs.items()
                if n != BASE
            },
            "causal64_at_10_px": CAUSAL64_AT_10[p],
        }
    return out


def print_summary(out: dict) -> None:
    for p, r in out.items():
        print(
            f"\n{p} ({r['n_clips']} clips), per-frame linear, mean-radius MAE at +10 (frames 39-48)"
        )
        for n, v in r["mae_at_10_px"].items():
            g = r["gain_over_context_8"].get(n)
            ci = (
                f"  gain over ctx 8 {g['value']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]"
                if g
                else ""
            )
            print(f"  context {n:2d}: {v:.2f} px{ci}")
        print(f"  causal-64, context 8 (Step 16): {r['causal64_at_10_px']:.2f} px")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", required=True, type=Path)
    ap.add_argument("--gate1", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = report(*stitched_context(args.pooled, args.gate1))
    args.out.write_text(json.dumps(out, indent=1))
    print_summary(out)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
