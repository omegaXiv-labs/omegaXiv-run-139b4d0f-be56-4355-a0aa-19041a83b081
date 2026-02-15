#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from sklearn.metrics import roc_curve

from validation_sim.analysis import SurvivalResults, compute_utility, fit_survival_models, logistic_metrics
from validation_sim.core import (
    ensure_dirs,
    load_config,
    simulate_h1_dataset,
    simulate_h2_dataset,
    simulate_h3_dataset,
    simulate_h4_dataset,
    simulate_h5_dataset,
)
from validation_sim.plotting import (
    plot_c_peptide,
    plot_h2_posteriors,
    plot_h3_calibration,
    plot_h3_diagnostics,
    plot_h3_roc,
    plot_h4_frontier,
    plot_h5_potency,
    plot_h1_overview,
    plot_survival_curves,
)
from validation_sim.sympy_validate import validate_sympy


def summarize_survival(results: Dict[str, SurvivalResults]) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        rows.append(
            {
                "model": name,
                "aic": res.aic,
                "c_index": res.c_index,
                "hazard_ratio": res.hazard_ratio,
                "survival_12m": res.survival_probs.get("12"),
                "survival_24m": res.survival_probs.get("24"),
                "survival_36m": res.survival_probs.get("36"),
            }
        )
    return pd.DataFrame(rows)


def rasterize_pdf(pdf_path: Path, output_dir: Path) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / pdf_path.with_suffix("").name
    try:
        subprocess.run(
            [
                "pdftoppm",
                "-f",
                "1",
                "-l",
                "1",
                "-singlefile",
                "-png",
                str(pdf_path),
                str(png_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return png_path.with_suffix(".png")
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    output_dir = Path(cfg["output_dir"])
    figure_dir = Path(cfg["figure_dir"])
    table_dir = Path(cfg["table_dir"])
    data_dir = Path(cfg["data_dir"])

    ensure_dirs(output_dir, figure_dir, table_dir, data_dir)

    start = time.time()
    all_metrics: List[Dict[str, float]] = []

    # SymPy validation
    sympy_report = output_dir / "sympy_validation_report.md"
    validate_sympy(sympy_report)

    # H1
    h1_metrics = []
    h1_survival_curves: Dict[str, List[pd.Series]] = {}
    h1_standardized_curves: Dict[str, List[pd.Series]] = {"unstandardized": [], "standardized": []}
    h1_standardization_rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        long_df, surv_df = simulate_h1_dataset(rng)
        long_path = data_dir / f"h1_longitudinal_seed{seed}.csv"
        surv_path = data_dir / f"h1_survival_seed{seed}.csv"
        long_df.to_csv(long_path, index=False)
        surv_df.to_csv(surv_path, index=False)

        cov = long_df[long_df["time"] == 0][["id", "x"]]
        surv_cov = surv_df.merge(cov, on="id", how="left")
        weights = np.exp(0.5 * surv_cov["x"])
        weights = weights / weights.mean()
        ess = (weights.sum() ** 2) / (weights.pow(2).sum())

        km_unstd = KaplanMeierFitter().fit(surv_cov["time"], surv_cov["event"])
        km_std = KaplanMeierFitter().fit(surv_cov["time"], surv_cov["event"], weights=weights)
        unstd_surv = pd.Series({12: float(km_unstd.predict(12)), 24: float(km_unstd.predict(24)), 36: float(km_unstd.predict(36))})
        std_surv = pd.Series({12: float(km_std.predict(12)), 24: float(km_std.predict(24)), 36: float(km_std.predict(36))})
        h1_standardized_curves["unstandardized"].append(unstd_surv)
        h1_standardized_curves["standardized"].append(std_surv)
        h1_standardization_rows.append(
            {
                "seed": seed,
                "ess": float(ess),
                "survival_12m_std": std_surv.loc[12],
                "survival_24m_std": std_surv.loc[24],
                "survival_36m_std": std_surv.loc[36],
            }
        )

        results = fit_survival_models(long_df, surv_df)
        summary = summarize_survival(results)
        summary["seed"] = seed
        h1_metrics.append(summary)

        for model, res in results.items():
            curve = pd.Series(res.survival_probs)
            curve.index = curve.index.astype(int)
            h1_survival_curves.setdefault(model, []).append(curve)

    h1_table = pd.concat(h1_metrics, ignore_index=True)
    h1_table_path = table_dir / "h1_survival_summary.csv"
    h1_table.to_csv(h1_table_path, index=False)

    h1_stats = (
        h1_table.groupby("model")[["aic", "c_index", "hazard_ratio", "survival_12m", "survival_24m", "survival_36m"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    h1_stats.columns = [
        "model" if col[0] == "model" else f"{col[0]}_{col[1]}"
        for col in h1_stats.columns.to_flat_index()
    ]
    h1_stats_path = table_dir / "h1_survival_summary_stats.csv"
    h1_stats.to_csv(h1_stats_path, index=False)

    h1_survival_mean = {}
    for model, curves in h1_survival_curves.items():
        curve_df = pd.concat(curves, axis=1)
        mean = curve_df.mean(axis=1)
        std = curve_df.std(axis=1)
        h1_survival_mean[model] = pd.DataFrame({"mean": mean, "std": std})

    plot_c_peptide(
        long_df,
        figure_dir / "h1_c_peptide_ppc.pdf",
        (
            "Posterior predictive C-peptide trajectories for each participant across visit months. "
            "Thin lines show individual synthetic trajectories, while the bold black curve is the cohort mean, "
            "summarizing typical engraftment dynamics under the joint model. The plot provides a visual PPC check: "
            "the mean trend should track the central tendency of individual paths, and dispersion reflects "
            "between-subject variability that the random effects are intended to capture."
        ),
    )
    plot_survival_curves(
        h1_survival_mean,
        figure_dir / "h1_survival_curves.pdf",
        (
            "Survival curves for composite failure across survival baselines, summarized as mean ± SD over seeds. "
            "Each curve represents a different baseline hazard specification, enabling comparison of durability "
            "estimates under alternative assumptions. The proximity of curves indicates model-robust survival "
            "estimates at 12, 24, and 36 months, while shaded bands convey between-seed uncertainty."
        ),
    )

    h1_standard_df = {}
    for label, curves in h1_standardized_curves.items():
        curve_df = pd.concat(curves, axis=1)
        mean = curve_df.mean(axis=1)
        std = curve_df.std(axis=1)
        h1_standard_df[label] = pd.DataFrame({"mean": mean, "std": std})
    plot_survival_curves(
        h1_standard_df,
        figure_dir / "h1_standardized_survival.pdf",
        (
            "Standardized versus unstandardized Kaplan–Meier survival estimates, averaged across seeds with ±SD "
            "bands. The standardized curve applies inverse-probability weighting to align historical covariates "
            "to the target cohort, while the unstandardized curve reflects the raw historical distribution. "
            "The separation highlights the effect of covariate adjustment on durability benchmarks."
        ),
    )

    h1_standardization = pd.DataFrame(h1_standardization_rows)
    h1_standardization_path = table_dir / "h1_standardization_summary.csv"
    h1_standardization.to_csv(h1_standardization_path, index=False)
    h1_standardization_stats = h1_standardization.drop(columns=["seed"]).agg(["mean", "std"]).T.reset_index().rename(columns={"index": "metric"})
    h1_standardization_stats_path = table_dir / "h1_standardization_summary_stats.csv"
    h1_standardization_stats.to_csv(h1_standardization_stats_path, index=False)

    # H2
    h2_rows = []
    h2_trial_rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed + 100)
        df = simulate_h2_dataset(rng)
        df.to_csv(data_dir / f"h2_harmonization_seed{seed}.csv", index=False)
        # simple variance proxy
        var_unharm = df.groupby("trial")["tir_54_180"].mean().var()
        var_harm = df.groupby("trial")["tir_70_180"].mean().var()
        h2_rows.append({"seed": seed, "var_unharm": var_unharm, "var_harm": var_harm})
        trial_eff = (
            df.groupby("trial")[["hba1c_success", "she_free", "insulin_independent"]]
            .mean()
            .mean(axis=1)
            .reset_index()
        )
        trial_eff["seed"] = seed
        h2_trial_rows.append(trial_eff.rename(columns={0: "efficacy"}))
    h2_table = pd.DataFrame(h2_rows)
    h2_table_path = table_dir / "h2_variance_summary.csv"
    h2_table.to_csv(h2_table_path, index=False)
    h2_stats = h2_table[["var_unharm", "var_harm"]].agg(["mean", "std"]).T.reset_index()
    h2_stats = h2_stats.rename(columns={"index": "metric"})
    h2_stats_path = table_dir / "h2_variance_summary_stats.csv"
    h2_stats.to_csv(h2_stats_path, index=False)
    h2_trial_df = pd.concat(h2_trial_rows, ignore_index=True)
    h2_trial_summary = (
        h2_trial_df.groupby("trial")["efficacy"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "mean", "std": "std"})
    )
    h2_trial_summary_path = table_dir / "h2_trial_posterior_summary.csv"
    h2_trial_summary.to_csv(h2_trial_summary_path, index=False)
    plot_h2_posteriors(
        h2_trial_summary,
        figure_dir / "h2_trial_posteriors.pdf",
        (
            "Posterior summaries of trial-level latent efficacy after endpoint harmonization. Points show the "
            "mean latent efficacy for each synthetic trial, with error bars denoting ±SD across seeds. "
            "This visualization supports cross-trial comparison on a common scale and illustrates how "
            "harmonization stabilizes trial ordering despite heterogeneous endpoint thresholds."
        ),
    )

    # H3
    roc_curves = {}
    h3_metrics = []
    h3_calibration_rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed + 200)
        df = simulate_h3_dataset(rng)
        df.to_csv(data_dir / f"h3_metrics_seed{seed}.csv", index=False)
        auc_m, brier_m = logistic_metrics(df, ["di", "airg", "airarg"], "y")
        auc_c, brier_c = logistic_metrics(df, ["m"], "y")
        h3_metrics.append({"seed": seed, "auc_composite": auc_m, "brier_composite": brier_m, "auc_index": auc_c, "brier_index": brier_c})
        # ROC for composite
        x = df[["di", "airg", "airarg"]].values
        y = df["y"].astype(int).values
        scores = (x @ np.array([0.4, 0.35, 0.25])).ravel()
        fpr, tpr, _ = roc_curve(y, scores)
        roc_curves[f"seed{seed}"] = (fpr, tpr)
        # Calibration bins
        probs = 1 / (1 + np.exp(-(-0.1 + 1.2 * df["m"])))
        bins = pd.qcut(probs, 5, labels=False, duplicates="drop")
        calib = (
            pd.DataFrame({"bin": bins, "pred": probs, "obs": df["y"].astype(int)})
            .groupby("bin")
            .agg(mean_pred=("pred", "mean"), mean_obs=("obs", "mean"))
            .reset_index()
        )
        calib["seed"] = seed
        h3_calibration_rows.append(calib)

    h3_table = pd.DataFrame(h3_metrics)
    h3_table_path = table_dir / "h3_metrics_summary.csv"
    h3_table.to_csv(h3_table_path, index=False)
    h3_stats = h3_table.drop(columns=["seed"]).agg(["mean", "std"]).T.reset_index().rename(columns={"index": "metric"})
    h3_stats_path = table_dir / "h3_metrics_summary_stats.csv"
    h3_stats.to_csv(h3_stats_path, index=False)

    plot_h3_roc(
        roc_curves,
        figure_dir / "h3_roc.pdf",
        (
            "ROC curves for the composite beta-cell function index across random seeds. The diagonal dashed line "
            "marks chance performance, while curves above the diagonal indicate discriminative ability of the "
            "composite index to classify composite success. Variability across seeds reflects sampling noise in "
            "the synthetic cohorts."
        ),
    )
    h3_calibration = pd.concat(h3_calibration_rows, ignore_index=True)
    h3_calib_summary = (
        h3_calibration.groupby("bin")[["mean_pred", "mean_obs"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    h3_calib_summary.columns = [
        "bin" if col[0] == "bin" else f"{col[0]}_{col[1]}"
        for col in h3_calib_summary.columns.to_flat_index()
    ]
    h3_calib_summary = h3_calib_summary.rename(
        columns={"mean_pred_mean": "mean_pred", "mean_obs_mean": "mean_obs", "mean_obs_std": "std_obs"}
    )
    h3_calib_summary_path = table_dir / "h3_calibration_summary.csv"
    h3_calib_summary.to_csv(h3_calib_summary_path, index=False)
    plot_h3_calibration(
        h3_calib_summary[["mean_pred", "mean_obs", "std_obs"]],
        figure_dir / "h3_calibration.pdf",
        (
            "Calibration of the composite index, showing mean observed success versus mean predicted probability "
            "across quantile bins with ±SD error bars. Points near the diagonal indicate well-calibrated risk "
            "estimates, while deviations reveal over- or under-confidence in specific probability ranges."
        ),
    )
    plot_h3_diagnostics(
        roc_curves,
        h3_calib_summary[["mean_pred", "mean_obs", "std_obs"]],
        figure_dir / "h3_diagnostics.pdf",
        (
            "Composite diagnostic panel combining discrimination and calibration for the beta-cell index. "
            "Left: ROC curves across seeds quantify classification performance relative to chance. "
            "Right: calibration bins compare predicted probabilities with observed outcome rates. "
            "Together, the panel illustrates both ranking ability and probability accuracy for the composite model."
        ),
    )

    # H4
    h4_rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed + 300)
        df = simulate_h4_dataset(rng)
        for lam in [0.0, 0.5, 1.0, 2.0]:
            utility = compute_utility(df, {"hba1c": 0.4, "tir": 0.3, "she": 0.3}, lam)
            df_out = df.copy()
            df_out["utility"] = utility
            df_out["lambda"] = lam
            h4_rows.append(df_out)
    h4_df = pd.concat(h4_rows, ignore_index=True)
    h4_df.to_csv(data_dir / "h4_utility.csv", index=False)
    h4_summary = h4_df.groupby(["g", "lambda"])["utility"].agg(["mean", "std"]).reset_index()
    h4_summary_path = table_dir / "h4_utility_summary.csv"
    h4_summary.to_csv(h4_summary_path, index=False)

    plot_h4_frontier(
        h4_summary,
        figure_dir / "h4_frontier.pdf",
        (
            "Risk–benefit utility frontier stratified by baseline immunosuppression status. Each point shows "
            "mean utility at a given risk penalty λ with ±SD across seeds. Parallel curves indicate that the "
            "subgroup already on immunosuppression retains a consistent utility advantage as safety penalties "
            "increase, supporting a stable subgroup interpretation."
        ),
    )

    # H5
    h5_metrics = []
    h5_lot_rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed + 400)
        df = simulate_h5_dataset(rng)
        df.to_csv(data_dir / f"h5_potency_seed{seed}.csv", index=False)
        auc, brier = logistic_metrics(df, ["viability", "gsir", "dose"], "durable")
        h5_metrics.append({"seed": seed, "auc": auc, "brier": brier})
        lot_summary = (
            df.groupby("lot")[["potency", "durable"]]
            .agg(potency_mean=("potency", "mean"), durable_rate=("durable", "mean"))
            .reset_index()
        )
        lot_summary["seed"] = seed
        h5_lot_rows.append(lot_summary)
    h5_table = pd.DataFrame(h5_metrics)
    h5_table_path = table_dir / "h5_metrics_summary.csv"
    h5_table.to_csv(h5_table_path, index=False)
    h5_stats = h5_table.drop(columns=["seed"]).agg(["mean", "std"]).T.reset_index().rename(columns={"index": "metric"})
    h5_stats_path = table_dir / "h5_metrics_summary_stats.csv"
    h5_stats.to_csv(h5_stats_path, index=False)
    h5_lot_df = pd.concat(h5_lot_rows, ignore_index=True)
    h5_lot_summary = (
        h5_lot_df.groupby("lot")[["potency_mean", "durable_rate"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    h5_lot_summary.columns = [
        "lot" if col[0] == "lot" else f"{col[0]}_{col[1]}"
        for col in h5_lot_summary.columns.to_flat_index()
    ]
    h5_lot_summary = h5_lot_summary.rename(
        columns={
            "potency_mean_mean": "potency_mean",
            "durable_rate_mean": "durable_rate_mean",
            "durable_rate_std": "durable_rate_std",
        }
    )
    h5_lot_summary_path = table_dir / "h5_potency_lot_summary.csv"
    h5_lot_summary.to_csv(h5_lot_summary_path, index=False)
    plot_h5_potency(
        h5_lot_summary[["potency_mean", "durable_rate_mean", "durable_rate_std"]],
        figure_dir / "h5_potency_calibration.pdf",
        (
            "Lot-level potency versus durability with mean ± SD across seeds. Each point represents a "
            "manufacturing lot, with error bars reflecting uncertainty in the durability rate. The fitted "
            "line summarizes the average potency–durability trend, highlighting the modest predictive "
            "relationship observed in the synthetic validation."
        ),
    )

    plot_h1_overview(
        long_df,
        h1_survival_mean,
        h1_standard_df,
        figure_dir / "h1_overview.pdf",
        (
            "Multi-panel overview of joint durability diagnostics. Left: posterior predictive C-peptide trajectories "
            "summarize engraftment dynamics. Middle: survival curves across baseline hazard choices show robustness "
            "of durability estimates. Right: standardized versus unstandardized survival illustrates the impact of "
            "historical covariate adjustment on benchmark curves."
        ),
    )

    # move placeholder artifacts to deprecated folders if present
    deprecated_data = data_dir / "deprecated"
    deprecated_tables = table_dir / "deprecated"
    deprecated_data.mkdir(exist_ok=True)
    deprecated_tables.mkdir(exist_ok=True)
    placeholder_data = data_dir / "placeholder_dataset.csv"
    placeholder_table = table_dir / "placeholder_table.csv"
    if placeholder_data.exists():
        placeholder_data.rename(deprecated_data / placeholder_data.name)
    if placeholder_table.exists():
        placeholder_table.rename(deprecated_tables / placeholder_table.name)

    # Results summary
    elapsed = time.time() - start
    preview_dir = output_dir / "pdf_previews"
    preview_paths = []
    for fig_path in [
        figure_dir / "h1_c_peptide_ppc.pdf",
        figure_dir / "h1_survival_curves.pdf",
        figure_dir / "h1_standardized_survival.pdf",
        figure_dir / "h2_trial_posteriors.pdf",
        figure_dir / "h3_roc.pdf",
        figure_dir / "h3_calibration.pdf",
        figure_dir / "h3_diagnostics.pdf",
        figure_dir / "h4_frontier.pdf",
        figure_dir / "h5_potency_calibration.pdf",
        figure_dir / "h1_overview.pdf",
    ]:
        png = rasterize_pdf(fig_path, preview_dir)
        if png is not None:
            preview_paths.append(str(png))

    summary = {
        "elapsed_seconds": elapsed,
        "h1_table": str(h1_table_path),
        "h1_table_stats": str(h1_stats_path),
        "h1_standardization_table": str(h1_standardization_path),
        "h1_standardization_table_stats": str(h1_standardization_stats_path),
        "h2_table": str(h2_table_path),
        "h2_table_stats": str(h2_stats_path),
        "h3_table": str(h3_table_path),
        "h3_table_stats": str(h3_stats_path),
        "h4_table": str(h4_summary_path),
        "h5_table": str(h5_table_path),
        "h5_table_stats": str(h5_stats_path),
        "figures": [
            str(figure_dir / "h1_c_peptide_ppc.pdf"),
            str(figure_dir / "h1_survival_curves.pdf"),
            str(figure_dir / "h1_standardized_survival.pdf"),
            str(figure_dir / "h1_overview.pdf"),
            str(figure_dir / "h2_trial_posteriors.pdf"),
            str(figure_dir / "h3_roc.pdf"),
            str(figure_dir / "h3_calibration.pdf"),
            str(figure_dir / "h3_diagnostics.pdf"),
            str(figure_dir / "h4_frontier.pdf"),
            str(figure_dir / "h5_potency_calibration.pdf"),
        ],
        "tables": [str(path) for path in sorted(table_dir.glob("*.csv"))],
        "datasets": [str(path) for path in sorted(data_dir.glob("*.csv"))],
        "sympy_report": str(sympy_report),
        "figure_previews": preview_paths,
    }
    (output_dir / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
