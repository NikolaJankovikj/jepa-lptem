"""Feature-cache audit: the spatial check's window sample."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from audit_features import split_windows
from train_probes import split_by_clip


def test_split_windows_has_train_and_test_with_one_window_per_clip():
    # The causal-64 cache: 2000 clips, one window each. Sampling all windows with
    # the split's seed used to pick exactly the val/test clips, leaving train empty.
    class Cache:
        meta = [{"clip": f"clip_{k:04d}"} for k in range(2000)]
        files = meta

    train, test = split_windows(Cache(), 400, np.random.default_rng(0), seed=0)
    assert (len(train), len(test)) == (320, 80)
    split = split_by_clip([m["clip"] for m in Cache.meta], seed=0)
    assert all(Cache.meta[i]["clip"] in split["train"] for i in train)
    assert all(Cache.meta[i]["clip"] not in split["train"] for i in test)
