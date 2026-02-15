import numpy as np
import pandas as pd

from validation_sim.analysis import logistic_metrics
from validation_sim.core import simulate_h3_dataset


def test_logistic_metrics_runs():
    rng = np.random.default_rng(0)
    df = simulate_h3_dataset(rng, n=50)
    auc, brier = logistic_metrics(df, ["di", "airg", "airarg"], "y")
    assert 0.0 <= auc <= 1.0
    assert 0.0 <= brier <= 1.0
