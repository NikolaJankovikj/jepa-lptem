"""Step 16 prediction 3: the pooled comparison credits the cache with less reading noise."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from causal_long_pooled import report


def write_run(tmp_path, name, noise, dataset):
    """One cache's pooled file (the radius along a fixed direction, plus noise) and
    its probe split. ``dataset``: radius (W, 19), meta, split, shared by both caches."""
    radius = dataset["radius"]
    rng = np.random.default_rng(1)
    direction = rng.normal(size=(1, 1, 32))
    mean = radius[..., None] * direction + noise * rng.normal(size=(*radius.shape, 32))
    targets = np.stack([radius // 2, radius, np.pi * radius**2], axis=-1)
    np.savez(
        tmp_path / f"dynamics-v1-{name}-31-pooled.npz",
        mean=mean.astype(np.float16),
        targets=targets.astype(np.float32),
        meta=json.dumps(dataset["meta"]),
    )
    probes = tmp_path / f"probes-{name}"
    probes.mkdir()
    (probes / "metrics.json").write_text(json.dumps({"split": dataset["split"]}))


def growing_clips(w=200):
    """Clips whose mean radius grows linearly, half diffusion and half reaction."""
    rng = np.random.default_rng(0)
    clips = [f"clip_{i:04d}" for i in range(w)]
    return {
        "radius": 5 + rng.uniform(0.05, 0.3, (w, 1)) * np.arange(19)[None],
        "meta": [
            {
                "clip": c,
                "process": ("diffusion", "reaction")[i % 2],
                "stratum": "physics",
            }
            for i, c in enumerate(clips)
        ],
        "split": {"train": clips[:120], "val": clips[120:150], "test": clips[150:]},
    }


def test_less_reading_noise_gives_a_positive_per_frame_minus_causal_gap(tmp_path):
    dataset = growing_clips()
    write_run(tmp_path, "causal64", 0.05, dataset)
    write_run(tmp_path, "perframe", 0.6, dataset)
    out = report(tmp_path, tmp_path)
    for r in out["processes"].values():
        assert r["n_clips"] == 25
        assert r["perframe_minus_causal64_reading_error"]["ci"][0] > 0
        assert r["perframe_minus_causal64_linear_at_10"]["value"] > 0
        assert r["linear_gain_over_held_at_10"]["causal64"]["ci"][0] > 0
