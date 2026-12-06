"""Step 16 Part A report: the share of the leaky gap that causal-64 closes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from causal_long_report import gap_closed


def test_gap_closed_is_paired_share_of_the_leaky_gap():
    def run(point, draws):
        return ({"r2_count": point}, {"r2_count": np.array(draws)})

    boot = {
        "causal64": run(0.76, [0.75, 0.77]),
        "perframe": run(0.72, [0.70, 0.73]),
        "leaky": run(0.80, [0.80, 0.81]),
    }
    out = gap_closed(boot)
    assert np.isclose(out["value"], 0.5)
    assert np.allclose(out["ci"], np.percentile([0.5, 0.5], [2.5, 97.5]))
