from __future__ import annotations

from pathlib import Path
from textwrap import fill
from typing import Dict, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_STYLE_SET = False


def _set_style() -> None:
    global _STYLE_SET
    if _STYLE_SET:
        return
    sns.set_theme(style="whitegrid", context="talk", palette="deep")
    _STYLE_SET = True


def _add_caption(fig: plt.Figure, caption: str) -> None:
    wrapped = fill(caption, width=110)
    fig.text(0.5, -0.04, wrapped, ha="center", va="top", fontsize=9)


def save_pdf(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, format="pdf")
    plt.close(fig)


def plot_c_peptide(long_df: pd.DataFrame, output_path: Path, caption: str) -> None:
    _set_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for pid, grp in long_df.groupby("id"):
        ax.plot(grp["time"], grp["c_peptide"], color="steelblue", alpha=0.2)
    mean = long_df.groupby("time")["c_peptide"].mean()
    ax.plot(mean.index, mean.values, color="black", label="Mean trajectory")
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("C-peptide (a.u.)")
    ax.legend()
    ax.set_title("C-peptide Trajectories")
    _add_caption(fig, f"Caption: {caption}")
    save_pdf(fig, output_path)


def plot_survival_curves(curves: Dict[str, pd.DataFrame], output_path: Path, caption: str) -> None:
    _set_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for label, df in curves.items():
        ax.plot(df.index, df["mean"], label=label)
        if "std" in df.columns:
            ax.fill_between(df.index, df["mean"] - df["std"], df["mean"] + df["std"], alpha=0.2)
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.legend()
    ax.set_title("Survival Curves")
    _add_caption(fig, f"Caption: {caption}")
    save_pdf(fig, output_path)


def plot_h3_roc(
    curves: Dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: Path,
    caption: str,
) -> None:
    _set_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for label, (fpr, tpr) in curves.items():
        ax.plot(fpr, tpr, label=label)
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.set_title("ROC Curves")
    _add_caption(fig, f"Caption: {caption}")
    save_pdf(fig, output_path)


def plot_h2_posteriors(df: pd.DataFrame, output_path: Path, caption: str) -> None:
    _set_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.errorbar(
        df["trial"],
        df["mean"],
        yerr=df["std"],
        fmt="o",
        capsize=3,
        label="Trial efficacy (mean±std)",
    )
    ax.set_xlabel("Trial")
    ax.set_ylabel("Latent efficacy (a.u.)")
    ax.set_title("Trial-Level Efficacy Posteriors")
    ax.legend()
    _add_caption(fig, f"Caption: {caption}")
    save_pdf(fig, output_path)


def plot_h3_calibration(df: pd.DataFrame, output_path: Path, caption: str) -> None:
    _set_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.errorbar(
        df["mean_pred"],
        df["mean_obs"],
        yerr=df["std_obs"],
        fmt="o",
        capsize=3,
        label="Observed rate",
    )
    ax.plot([0, 1], [0, 1], "k--", label="Ideal")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed probability")
    ax.set_title("Calibration Curve")
    ax.legend()
    _add_caption(fig, f"Caption: {caption}")
    save_pdf(fig, output_path)


def plot_h5_potency(df: pd.DataFrame, output_path: Path, caption: str) -> None:
    _set_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.errorbar(
        df["potency_mean"],
        df["durable_rate_mean"],
        yerr=df["durable_rate_std"],
        fmt="o",
        capsize=3,
        label="Lot-level mean±std",
    )
    coef = np.polyfit(df["potency_mean"], df["durable_rate_mean"], 1)
    xs = np.linspace(df["potency_mean"].min(), df["potency_mean"].max(), 100)
    ax.plot(xs, coef[0] * xs + coef[1], color="black", label="Linear fit")
    ax.set_xlabel("Potency score (a.u.)")
    ax.set_ylabel("Durability rate")
    ax.set_title("Potency vs Durability")
    ax.legend()
    _add_caption(fig, f"Caption: {caption}")
    save_pdf(fig, output_path)


def plot_h4_frontier(df: pd.DataFrame, output_path: Path, caption: str) -> None:
    _set_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for g, grp in df.groupby("g"):
        if "std" in grp.columns:
            ax.errorbar(
                grp["lambda"],
                grp["mean"],
                yerr=grp["std"],
                fmt="o",
                label=f"g={g}",
                capsize=3,
            )
        else:
            ax.scatter(grp["lambda"], grp["utility"], label=f"g={g}", alpha=0.7)
    ax.set_xlabel("Lambda (risk penalty)")
    ax.set_ylabel("Utility (a.u.)")
    ax.legend()
    ax.set_title("Risk-Benefit Frontier")
    _add_caption(fig, f"Caption: {caption}")
    save_pdf(fig, output_path)


def plot_h1_overview(
    long_df: pd.DataFrame,
    survival_curves: Dict[str, pd.DataFrame],
    standardization_curves: Dict[str, pd.DataFrame],
    output_path: Path,
    caption: str,
) -> None:
    _set_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    ax = axes[0]
    for _, grp in long_df.groupby("id"):
        ax.plot(grp["time"], grp["c_peptide"], color="steelblue", alpha=0.2)
    mean = long_df.groupby("time")["c_peptide"].mean()
    ax.plot(mean.index, mean.values, color="black", label="Mean trajectory")
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("C-peptide (a.u.)")
    ax.set_title("C-peptide PPC")
    ax.legend()

    ax = axes[1]
    for label, df in survival_curves.items():
        ax.plot(df.index, df["mean"], label=label)
        if "std" in df.columns:
            ax.fill_between(df.index, df["mean"] - df["std"], df["mean"] + df["std"], alpha=0.2)
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.set_title("Survival Baselines")
    ax.legend(fontsize=8)

    ax = axes[2]
    for label, df in standardization_curves.items():
        ax.plot(df.index, df["mean"], label=label)
        if "std" in df.columns:
            ax.fill_between(df.index, df["mean"] - df["std"], df["mean"] + df["std"], alpha=0.2)
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.set_title("Standardization")
    ax.legend(fontsize=8)

    _add_caption(fig, f"Caption: {caption}")
    save_pdf(fig, output_path)


def plot_h3_diagnostics(
    roc_curves: Dict[str, tuple[np.ndarray, np.ndarray]],
    calibration_df: pd.DataFrame,
    output_path: Path,
    caption: str,
) -> None:
    _set_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    ax = axes[0]
    for label, (fpr, tpr) in roc_curves.items():
        ax.plot(fpr, tpr, label=label)
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.errorbar(
        calibration_df["mean_pred"],
        calibration_df["mean_obs"],
        yerr=calibration_df["std_obs"],
        fmt="o",
        capsize=3,
        label="Observed rate",
    )
    ax.plot([0, 1], [0, 1], "k--", label="Ideal")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed probability")
    ax.set_title("Calibration")
    ax.legend(fontsize=8)

    _add_caption(fig, f"Caption: {caption}")
    save_pdf(fig, output_path)
