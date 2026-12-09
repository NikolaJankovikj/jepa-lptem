"""Step 16 Part B report: paired F1 gains over the context mean."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from causal_long_forecast import report

METHODS = ["model", "persistence", "ctxmean", "floor"]


def run(model_tp, rng):
    """40 clips x 2 snippets per process; 10 GT particles per frame; every method
    predicts 10, the context mean finds 5, the model ``model_tp`` (+ noise)."""
    n = 2 * 40 * 2
    tp = np.zeros((n, 4, 10))
    tp[:, 2] = 5
    tp[:, 0] = model_tp + rng.integers(-1, 2, (n, 10))
    return {
        "clip": np.repeat([f"c{k:02d}" for k in range(80)], 2),
        "start": np.tile([31, 32], 80),
        "process": np.repeat(["diffusion", "reaction"], 80),
        "stratum": np.full(n, "physics"),
        "drift_speed": np.repeat(np.arange(80.0), 2),
        "methods": np.array(METHODS),
        "tp": tp, "n_pred": np.full((n, 4, 10), 10), "n_gt": np.full((n, 10), 10),
        "w2": np.zeros((n, 4, 10)), "meanr_err": np.zeros((n, 4, 10)),
    }


def test_b_rule_needs_a_gain_over_ctxmean_and_over_per_frame():
    rng = np.random.default_rng(0)
    better = report({"causal64": run(8, rng), "perframe": run(6, rng)})
    assert better["b_rule_pass"]
    assert np.isclose(better["b_rule"]["diffusion"]["gain"]["causal64"]["value"], 0.3, atol=0.02)
    same = report({"causal64": run(6, rng), "perframe": run(6, rng)})
    assert not same["b_rule_pass"]  # beats the context mean, but no more than per-frame
    # persistence finds 0 of 10, so the gain over it is the model's whole F1 (~0.8)
    assert np.isclose(better["over_persistence"]["reaction"]["gain"]["causal64"]["value"], 0.8, atol=0.05)
