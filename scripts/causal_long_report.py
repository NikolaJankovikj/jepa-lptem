"""Step 16 Part A: causal-64 vs per-frame vs leaky probes, on latent frames 31-49.

Reads each probe run's ``preds.npz`` against the tubelet ground truth, on the test
clips, physics stratum, with paired clip-bootstrap CIs (``encoder_compare_report``'s
machinery: every run resampled with the same clip draws). Detection and MSD come
from each run's ``metrics.json`` (no CI).

    uv run python scripts/causal_long_report.py --runs experiments/causal-long \
        --tubelets data/tubelets/dynamics-v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from encoder_compare_report import R2S, TestSet, bootstrap, ci, detection, diff
from snr_split import JUDGED_VARIABLE, SPLITS

RUNS = ("causal64", "perframe", "leaky")
FIRST_LATENT = 31


def load_run(run_dir: Path, row_of: dict) -> tuple[dict, tuple]:
    """One probe run's predictions by tubelet row, and its test clips."""
    m = json.loads((run_dir / "metrics.json").read_text())
    if m.get("from_latent") != FIRST_LATENT:
        msg = f"{run_dir}: probes not trained from latent {FIRST_LATENT}"
        raise SystemExit(msg)
    z = np.load(run_dir / "preds.npz")
    preds = {row_of[str(c)]: a for c, a in zip(z["clips"], z["attentive"], strict=True)}
    return preds, tuple(sorted(m["split"]["test"]))


def load(runs_dir: Path, tubelets: Path) -> tuple[TestSet, dict]:
    meta = [json.loads(line) for line in (tubelets / "meta.jsonl").open()]
    row_of = {m["clip"]: i for i, m in enumerate(meta)}
    loaded = {n: load_run(runs_dir / f"probes-{n}", row_of) for n in RUNS}
    runs = {n: preds for n, (preds, _) in loaded.items()}
    tests = {test for _, test in loaded.values()}
    if len(tests) != 1:
        msg = "runs differ in their test clips"
        raise SystemExit(msg)
    rows = [row_of[c] for c in tests.pop() if meta[row_of[c]]["stratum"] == "physics"]
    truth = np.load(tubelets / "gt.npz")["attentive"][:, FIRST_LATENT:]
    if {a.shape for r in runs.values() for a in r.values()} != {truth.shape[1:]}:
        msg = f"predictions are not latents {FIRST_LATENT}-49"
        raise SystemExit(msg)
    dose = np.array([m[JUDGED_VARIABLE] < SPLITS[JUDGED_VARIABLE] for m in meta])
    return TestSet(np.array(rows), truth, np.arange(truth.shape[1]), dose), runs


def gap_closed(boot: dict) -> dict:
    """(causal - per-frame) / (leaky - per-frame) on count R², paired draws."""
    c, p, l = (boot[n] for n in RUNS)
    point = (c[0]["r2_count"] - p[0]["r2_count"]) / (
        l[0]["r2_count"] - p[0]["r2_count"]
    )
    draws = (c[1]["r2_count"] - p[1]["r2_count"]) / (
        l[1]["r2_count"] - p[1]["r2_count"]
    )
    return {"value": point, "ci": ci(draws)}


def run_table(boot: dict, runs_dir: Path) -> dict:
    """Every statistic of every run with its CI, plus detection and MSD."""
    return {
        n: {
            **{s: {"value": v, "ci": ci(boot[n][1][s])} for s, v in boot[n][0].items()},
            **detection(runs_dir / f"probes-{n}"),
        }
        for n in RUNS
    }


def report(test: TestSet, runs: dict, runs_dir: Path) -> dict:
    boot = bootstrap(test, runs)
    a_rule = diff(boot, "causal64", "perframe", "r2_count")
    return {
        "n_test_clips_physics": len(test.rows),
        "runs": run_table(boot, runs_dir),
        "a_rule": {**a_rule, "pass": a_rule["ci"][0] > 0},
        "gap_closed_count": gap_closed(boot),
        "differences": [
            diff(boot, a, b, s)
            for a, b in (("causal64", "perframe"), ("leaky", "causal64"))
            for s in (*R2S, "reading_sd")
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--tubelets", required=True, type=Path)
    args = ap.parse_args()
    out = report(*load(args.runs, args.tubelets), args.runs)
    (args.runs / "reading.json").write_text(json.dumps(out, indent=1))
    print_summary(out)
    print(f"\nwrote {args.runs / 'reading.json'}")


def print_summary(out: dict) -> None:
    for n, r in out["runs"].items():
        print(
            f"{n:9s} "
            + "  ".join(
                f"{s} {r[s]['value']:.3f} [{r[s]['ci'][0]:.3f}, {r[s]['ci'][1]:.3f}]"
                for s in (*R2S, "reading_sd")
            )
            + f"  F1 {r['det_f1']:.3f}"
        )
    a = out["a_rule"]
    print(
        f"\nA-rule, count R² causal64 - perframe: {a['value']:+.3f} "
        f"[{a['ci'][0]:+.3f}, {a['ci'][1]:+.3f}]  -> {'PASS' if a['pass'] else 'FAIL'}"
    )
    g = out["gap_closed_count"]
    print(f"gap to leaky closed: {g['value']:.2f} [{g['ci'][0]:.2f}, {g['ci'][1]:.2f}]")


if __name__ == "__main__":
    main()
