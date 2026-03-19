import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class ExperimentConfig:
    output_dir: Path
    figure_dir: Path
    table_dir: Path
    data_dir: Path
    seeds: List[int]
    sweeps: Dict[str, List[str]]


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def simulate_h1_dataset(rng: np.random.Generator, n: int = 60) -> Tuple[pd.DataFrame, pd.DataFrame]:
    times = np.array([0, 3, 6, 12, 24, 36])
    baseline = rng.normal(0, 1, size=n)
    beta_true = 0.6
    gamma_true = 0.3
    h0 = 0.03

    rows = []
    cov_rows = []
    for i in range(n):
        a_i = rng.normal(2.0, 0.4)
        k_i = rng.normal(0.04, 0.01)
        b_i = rng.normal(0.2, 0.1)
        x_i = baseline[i]
        for t in times:
            m_it = a_i * math.exp(-k_i * t) + b_i
            c_it = m_it + rng.normal(0, 0.15)
            rows.append({"id": i, "time": t, "c_peptide": c_it, "m_true": m_it, "x": x_i})
        cov_rows.append({"id": i, "x": x_i, "a": a_i, "k": k_i, "b": b_i})

    long_df = pd.DataFrame(rows)
    cov_df = pd.DataFrame(cov_rows)

    # Simulate survival time using a simple discrete-time hazard approximation
    max_t = 36
    event_time = []
    event = []
    for i in range(n):
        last_t = 0
        failed = False
        for t in range(1, max_t + 1):
            m_it = cov_df.loc[i, "a"] * math.exp(-cov_df.loc[i, "k"] * t) + cov_df.loc[i, "b"]
            hazard = h0 * math.exp(-beta_true * m_it + gamma_true * cov_df.loc[i, "x"])
            if rng.uniform() < 1 - math.exp(-hazard):
                event_time.append(t)
                event.append(1)
                failed = True
                break
            last_t = t
        if not failed:
            event_time.append(last_t)
            event.append(0)
    surv_df = pd.DataFrame({"id": np.arange(n), "time": event_time, "event": event})
    return long_df, surv_df


def simulate_h2_dataset(rng: np.random.Generator, trials: int = 3, n_per: int = 40) -> pd.DataFrame:
    rows = []
    for j in range(trials):
        z_j = rng.normal(0, 1)
        for i in range(n_per):
            mean_glucose = 140 - 10 * z_j + rng.normal(0, 5)
            sd_glucose = 35 + rng.normal(0, 4)
            # approximate TIR by normal CDF difference
            def cdf(x: float) -> float:
                return 0.5 * (1 + math.erf((x - mean_glucose) / (sd_glucose * math.sqrt(2))))

            tir_70_180 = cdf(180) - cdf(70)
            tir_54_180 = cdf(180) - cdf(54)
            # endpoints via probit
            p_hba1c = 0.5 * (1 + math.erf((0.4 * z_j + rng.normal(0, 0.2)) / math.sqrt(2)))
            p_she = 0.5 * (1 + math.erf((0.6 * z_j + rng.normal(0, 0.2)) / math.sqrt(2)))
            p_ii = 0.5 * (1 + math.erf((0.5 * z_j + rng.normal(0, 0.2)) / math.sqrt(2)))
            rows.append(
                {
                    "trial": f"T{j+1}",
                    "z_true": z_j,
                    "tir_70_180": tir_70_180,
                    "tir_54_180": tir_54_180,
                    "hba1c_success": rng.uniform() < p_hba1c,
                    "she_free": rng.uniform() < p_she,
                    "insulin_independent": rng.uniform() < p_ii,
                }
            )
    return pd.DataFrame(rows)


def simulate_h3_dataset(rng: np.random.Generator, n: int = 80) -> pd.DataFrame:
    di = rng.normal(0, 1, n)
    airg = rng.normal(0.2, 1, n)
    airarg = rng.normal(-0.1, 1, n)
    weights = np.array([0.4, 0.35, 0.25])
    m = weights[0] * di + weights[1] * airg + weights[2] * airarg
    logits = -0.1 + 1.2 * m + rng.normal(0, 0.5, n)
    p = 1 / (1 + np.exp(-logits))
    y = rng.uniform(size=n) < p
    return pd.DataFrame({"di": di, "airg": airg, "airarg": airarg, "m": m, "y": y})


def simulate_h4_dataset(rng: np.random.Generator, n: int = 70) -> pd.DataFrame:
    g = rng.integers(0, 2, size=n)
    delta_hba1c = rng.normal(-1.0, 0.3, n)
    delta_tir = rng.normal(15, 5, n)
    she_free = rng.uniform(size=n) < (0.7 + 0.1 * g)
    sae = rng.poisson(0.6 + 0.2 * (1 - g), size=n)
    followup = rng.uniform(12, 36, size=n)
    return pd.DataFrame(
        {
            "g": g,
            "delta_hba1c": delta_hba1c,
            "delta_tir": delta_tir,
            "she_free": she_free,
            "sae": sae,
            "followup": followup,
        }
    )


def simulate_h5_dataset(rng: np.random.Generator, lots: int = 10, per_lot: int = 8) -> pd.DataFrame:
    rows = []
    for lot_idx in range(lots):
        viability = rng.normal(0.8, 0.05)
        gsir = rng.normal(1.5, 0.2)
        dose = rng.normal(1.0, 0.15)
        potency = 0.5 * viability + 0.3 * gsir + 0.2 * dose
        for _ in range(per_lot):
            logits = -0.4 + 1.4 * potency + rng.normal(0, 0.4)
            p = 1 / (1 + np.exp(-logits))
            y = rng.uniform() < p
            rows.append(
                {
                    "lot": f"L{lot_idx+1}",
                    "viability": viability,
                    "gsir": gsir,
                    "dose": dose,
                    "potency": potency,
                    "durable": y,
                }
            )
    return pd.DataFrame(rows)
