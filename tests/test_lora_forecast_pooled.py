"""Step 17 C-rule: frozen - LoRA differences are paired by window and signed so
that positive means LoRA is better."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from lora_forecast_pooled import process_result


def errors(linear, rng):
    shape = (40, 24)
    return {
        "persistence": np.full(shape, 3.0),
        "floor": np.full(shape, 0.7),
        "linear": linear + 0.1 * rng.standard_normal(shape),
    }


def test_lora_closer_at_24_gives_a_positive_paired_gain():
    rng = np.random.default_rng(0)
    runs = {"frozen": {"errors": errors(2.0, rng)}, "lora": {"errors": errors(1.5, rng)}}
    clips = np.repeat([f"clip_{i:02d}" for i in range(20)], 2)  # two windows per clip
    r = process_result(runs, np.arange(40), clips)
    assert r["n_windows"] == 40 and r["n_clips"] == 20
    assert r["frozen_minus_lora_linear_at_24"]["ci"][0] > 0.4
    assert abs(r["frozen_minus_lora_reading_error"]["value"]) < 1e-12
    assert r["runs"]["lora"]["linear_gain_over_persistence_at_24"]["value"] > 1.4
