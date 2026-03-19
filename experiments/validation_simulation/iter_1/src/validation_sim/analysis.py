from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullAFTFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split


@dataclass
class SurvivalResults:
    aic: float
    c_index: float
    hazard_ratio: float
    survival_probs: Dict[str, float]


def fit_survival_models(long_df: pd.DataFrame, surv_df: pd.DataFrame) -> Dict[str, SurvivalResults]:
    # derive 6-month c-peptide landmark
    landmark = (
        long_df[long_df["time"] == 6]
        .set_index("id")["c_peptide"]
        .rename("c_peptide_6m")
    )
    baseline = long_df.groupby("id")["c_peptide"].mean().rename("c_peptide_mean")
    cov = surv_df.join(landmark, on="id").join(baseline, on="id")
    cov = cov.fillna(cov["c_peptide_mean"].mean())

    results: Dict[str, SurvivalResults] = {}

    # Kaplan-Meier (unadjusted)
    kmf = KaplanMeierFitter().fit(cov["time"], cov["event"])
    km_surv = {
        "12": float(kmf.predict(12)),
        "24": float(kmf.predict(24)),
        "36": float(kmf.predict(36)),
    }
    results["kaplan_meier"] = SurvivalResults(
        aic=np.nan,
        c_index=np.nan,
        hazard_ratio=np.nan,
        survival_probs=km_surv,
    )

    # Cox PH baseline covariate
    cph = CoxPHFitter()
    cph.fit(cov[["time", "event", "c_peptide_mean"]], duration_col="time", event_col="event")
    hr = float(np.exp(cph.params_["c_peptide_mean"]))
    surv = cph.predict_survival_function(cov.iloc[[0]], times=[12, 24, 36]).iloc[:, 0]
    results["cox_baseline"] = SurvivalResults(
        aic=cph.AIC_partial_,
        c_index=cph.concordance_index_,
        hazard_ratio=hr,
        survival_probs={
            "12": float(surv.loc[12]),
            "24": float(surv.loc[24]),
            "36": float(surv.loc[36]),
        },
    )

    # Landmark Cox (6-month)
    cph_land = CoxPHFitter()
    cph_land.fit(cov[["time", "event", "c_peptide_6m"]], duration_col="time", event_col="event")
    hr_land = float(np.exp(cph_land.params_["c_peptide_6m"]))
    surv_land = cph_land.predict_survival_function(cov.iloc[[0]], times=[12, 24, 36]).iloc[:, 0]
    results["cox_landmark"] = SurvivalResults(
        aic=cph_land.AIC_partial_,
        c_index=cph_land.concordance_index_,
        hazard_ratio=hr_land,
        survival_probs={
            "12": float(surv_land.loc[12]),
            "24": float(surv_land.loc[24]),
            "36": float(surv_land.loc[36]),
        },
    )

    # Weibull AFT
    aft = WeibullAFTFitter()
    aft.fit(cov[["time", "event", "c_peptide_mean"]], duration_col="time", event_col="event")
    surv_aft = aft.predict_survival_function(cov.iloc[[0]], times=[12, 24, 36]).iloc[:, 0]
    results["weibull_aft"] = SurvivalResults(
        aic=aft.AIC_,
        c_index=aft.concordance_index_,
        hazard_ratio=float(np.exp(aft.params_.loc[("lambda_", "c_peptide_mean")])),
        survival_probs={
            "12": float(surv_aft.loc[12]),
            "24": float(surv_aft.loc[24]),
            "36": float(surv_aft.loc[36]),
        },
    )

    return results


def logistic_metrics(df: pd.DataFrame, features: list[str], target: str) -> Tuple[float, float]:
    x = df[features].values
    y = df[target].astype(int).values
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, y_train)
    prob = model.predict_proba(x_test)[:, 1]
    auc = roc_auc_score(y_test, prob)
    brier = brier_score_loss(y_test, prob)
    return float(auc), float(brier)


def compute_utility(df: pd.DataFrame, weights: Dict[str, float], lam: float) -> pd.Series:
    b = (
        weights["hba1c"] * df["delta_hba1c"]
        + weights["tir"] * df["delta_tir"]
        + weights["she"] * df["she_free"].astype(int)
    )
    r = df["sae"] / df["followup"]
    return b - lam * r
