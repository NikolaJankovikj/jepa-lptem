"""Two token forecasters on two caches, matched snippet for snippet: does the
candidate's forecaster beat the context mean (and persistence), and by more than the
control's? Step 16 Part B (causal-64 vs per-frame), Step 17 Part D (LoRA vs per-frame).

Reads both runs' ``snippets.npz`` (``eval_forecasts.py``) from ``<runs>/forecast-<name>``,
test physics stratum. Detection F1 is pooled over snippets, so CIs resample whole clips
and recompute it (2000 draws, seed 0, the same draws for every number).

    uv run python scripts/causal_long_forecast.py --runs experiments/causal-long
    uv run python scripts/causal_long_forecast.py --runs experiments/lora-forecast \
        --names lora100 perframe
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from gate2_followup import BOOT_SEED, N_BOOT

RUNS = ("causal64", "perframe")  # candidate, control
BASELINES = ("ctxmean", "persistence")  # the rule is judged on the first
B_PROCESSES = ("diffusion", "reaction")
B_HORIZON = 1
SIZE_HORIZON = 5


def load(runs_dir: Path, names: tuple[str, str] = RUNS) -> dict:
    runs = {n: dict(np.load(runs_dir / f"forecast-{n}" / "snippets.npz")) for n in names}

    keys = [list(zip(r["clip"], r["start"], strict=True)) for r in runs.values()]
    if keys[0] != keys[1]:
        msg = "the two runs did not score the same snippets"
        raise SystemExit(msg)
    return runs


def clip_sums(run: dict, rows: np.ndarray, h: int) -> tuple[np.ndarray, list]:
    """Per clip: summed (tp, n_pred) per method and n_gt at horizon ``h``."""
    clips, inverse = np.unique(run["clip"][rows], return_inverse=True)
    out = np.zeros((len(clips), len(run["methods"]), 3))
    for k, r in zip(inverse, rows, strict=True):
        out[k, :, 0] += run["tp"][r, :, h - 1]
        out[k, :, 1] += run["n_pred"][r, :, h - 1]
        out[k, :, 2] += run["n_gt"][r, h - 1]
    return out, list(clips)


def f1_gain(sums: np.ndarray, methods: list, baseline: str) -> float:
    """Pooled F1 of the model minus the baseline's."""
    tot = sums.sum(axis=0)
    f1 = 2 * tot[:, 0] / np.maximum(tot[:, 1] + tot[:, 2], 1)
    return float(f1[methods.index("model")] - f1[methods.index(baseline)])


def gains(runs: dict, rows: np.ndarray, picks: list, baseline: str) -> dict:
    """Point and bootstrap draws of each run's F1 gain over the baseline."""
    out = {}
    for name, run in runs.items():
        sums, _ = clip_sums(run, rows, B_HORIZON)
        methods = list(run["methods"])
        out[name] = (
            f1_gain(sums, methods, baseline),
            np.array([f1_gain(sums[p], methods, baseline) for p in picks]),
        )
    return out


def ci(draws: np.ndarray) -> list[float]:
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def process_result(runs: dict, rows: np.ndarray, baseline: str = BASELINES[0]) -> dict:
    """F1 gain over ``baseline`` per run, and candidate - control (first - second)."""
    cand, ctrl = runs
    n_clips = len(np.unique(runs[cand]["clip"][rows]))
    rng = np.random.default_rng(BOOT_SEED)
    picks = [rng.integers(0, n_clips, n_clips) for _ in range(N_BOOT)]
    g = gains(runs, rows, picks, baseline)
    (c, c_draws), (p, p_draws) = g[cand], g[ctrl]
    return {
        "n_clips": n_clips,
        "gain": {cand: {"value": c, "ci": ci(c_draws)}, ctrl: {"value": p, "ci": ci(p_draws)}},
        "candidate_minus_control": {"value": c - p, "ci": ci(c_draws - p_draws)},
    }


def size_gain(run: dict, rows: np.ndarray) -> float:
    """Mean size distance of the context mean minus the model's at +5 (px)."""
    w2 = run["w2"][rows, :, SIZE_HORIZON - 1]
    methods = list(run["methods"])
    return float(
        (w2[:, methods.index("ctxmean")] - w2[:, methods.index("model")]).mean()
    )


def b_rule(result: dict) -> dict:
    """Pass iff the candidate beats its context mean and beats the control's gain."""
    cand = next(iter(result["gain"]))
    result["pass"] = (
        result["gain"][cand]["ci"][0] > 0 and result["candidate_minus_control"]["ci"][0] > 0
    )
    return result


def report(runs: dict) -> dict:
    cand = next(iter(runs))
    ref = runs[cand]
    physics = ref["stratum"] == "physics"
    out = {"b_rule": {}, "over_persistence": {}, "drift_split": {}, "size_gain_px_at_5": {}}
    for proc in B_PROCESSES:
        rows = np.flatnonzero(physics & (ref["process"] == proc))
        out["b_rule"][proc] = b_rule(process_result(runs, rows))
        out["over_persistence"][proc] = process_result(runs, rows, "persistence")
        fast = ref["drift_speed"][rows] >= np.median(ref["drift_speed"][rows])
        out["drift_split"][proc] = {
            half: process_result(runs, rows[sel])["gain"][cand]
            for half, sel in (("slow", ~fast), ("fast", fast))
        }
        out["size_gain_px_at_5"][proc] = {
            n: size_gain(r, rows) for n, r in runs.items()
        }
    out["b_rule_pass"] = all(r["pass"] for r in out["b_rule"].values())
    return out


def fmt(d: dict) -> str:
    return f"{d['value']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"


def print_summary(out: dict) -> None:
    for proc in out["b_rule"]:
        print_process(out, proc)
    print(f"\nB-rule: {'PASS' if out['b_rule_pass'] else 'FAIL'}")


def print_process(out: dict, proc: str) -> None:
    d, sizes = out["drift_split"][proc], out["size_gain_px_at_5"][proc]
    for label, r in (("context mean", out["b_rule"][proc]),
                     ("persistence", out["over_persistence"][proc])):
        cand, ctrl = r["gain"]
        print(f"{proc} ({r['n_clips']} clips), F1 at +{B_HORIZON} model - {label}:")
        print(f"  {cand} {fmt(r['gain'][cand])}   {ctrl} {fmt(r['gain'][ctrl])}")
        verdict = f"  -> {'PASS' if r['pass'] else 'FAIL'}" if "pass" in r else ""
        print(f"  {cand} - {ctrl} {fmt(r['candidate_minus_control'])}{verdict}")
    print(f"  candidate gain, slow drift {fmt(d['slow'])}   fast drift {fmt(d['fast'])}")
    print(
        f"  size distance gain over context mean at +{SIZE_HORIZON}: "
        + "  ".join(f"{n} {v:+.3f} px" for n, v in sizes.items())
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--names", nargs=2, default=RUNS, help="candidate control")
    args = ap.parse_args()
    out = report(load(args.runs, tuple(args.names)))
    (args.runs / "forecast.json").write_text(json.dumps(out, indent=1))
    print_summary(out)
    print(f"\nwrote {args.runs / 'forecast.json'}")


if __name__ == "__main__":
    main()
