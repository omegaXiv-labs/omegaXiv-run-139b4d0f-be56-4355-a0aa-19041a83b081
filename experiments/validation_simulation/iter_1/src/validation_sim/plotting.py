from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(context="paper", style="whitegrid", font_scale=0.9)
PALETTE = sns.color_palette("deep")


def save_pdf(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, format="pdf")
    plt.close(fig)


def plot_c_peptide(long_df: pd.DataFrame, output_path: Path, caption: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    base_color = PALETTE[0]
    for pid, grp in long_df.groupby("id"):
        ax.plot(grp["time"], grp["c_peptide"], color=base_color, alpha=0.2)
    mean = long_df.groupby("time")["c_peptide"].mean()
    ax.plot(mean.index, mean.values, color="black", label="Mean trajectory", linewidth=2.0)
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("C-peptide (a.u.)")
    ax.legend()
    ax.set_title("C-peptide Trajectories")
    fig.text(0.5, -0.02, f"Caption: {caption}", ha="center", fontsize=9)
    save_pdf(fig, output_path)


def plot_survival_curves(curves: Dict[str, pd.DataFrame], output_path: Path, caption: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for idx, (label, df) in enumerate(curves.items()):
        color = PALETTE[idx % len(PALETTE)]
        ax.plot(df.index, df["mean"], label=label, color=color, linewidth=2.0)
        if "std" in df.columns:
            ax.fill_between(
                df.index,
                df["mean"] - df["std"],
                df["mean"] + df["std"],
                alpha=0.2,
                color=color,
            )
    ax.set_xlabel("Time (months)")
    ax.set_ylabel("Survival probability")
    ax.legend()
    ax.set_title("Survival Curves")
    fig.text(0.5, -0.02, f"Caption: {caption}", ha="center", fontsize=9)
    save_pdf(fig, output_path)


def plot_h3_roc(
    curves: Dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: Path,
    caption: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for idx, (label, (fpr, tpr)) in enumerate(curves.items()):
        color = PALETTE[idx % len(PALETTE)]
        ax.plot(fpr, tpr, label=label, color=color, alpha=0.6)
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    ax.set_title("ROC Curves")
    fig.text(0.5, -0.02, f"Caption: {caption}", ha="center", fontsize=9)
    save_pdf(fig, output_path)


def plot_h2_posteriors(df: pd.DataFrame, output_path: Path, caption: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.errorbar(
        df["trial"],
        df["mean"],
        yerr=df["std"],
        fmt="o",
        capsize=3,
        label="Trial efficacy (mean±std)",
        color=PALETTE[2],
    )
    ax.set_xlabel("Trial")
    ax.set_ylabel("Latent efficacy (a.u.)")
    ax.set_title("Trial-Level Efficacy Posteriors")
    ax.legend()
    fig.text(0.5, -0.02, f"Caption: {caption}", ha="center", fontsize=9)
    save_pdf(fig, output_path)


def plot_h3_calibration(df: pd.DataFrame, output_path: Path, caption: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.errorbar(
        df["mean_pred"],
        df["mean_obs"],
        yerr=df["std_obs"],
        fmt="o",
        capsize=3,
        label="Observed rate",
        color=PALETTE[3],
    )
    ax.plot([0, 1], [0, 1], "k--", label="Ideal")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed probability")
    ax.set_title("Calibration Curve")
    ax.legend()
    fig.text(0.5, -0.02, f"Caption: {caption}", ha="center", fontsize=9)
    save_pdf(fig, output_path)


def plot_h5_potency(df: pd.DataFrame, output_path: Path, caption: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.errorbar(
        df["potency_mean"],
        df["durable_rate_mean"],
        yerr=df["durable_rate_std"],
        fmt="o",
        capsize=3,
        label="Lot-level mean±std",
        color=PALETTE[4],
    )
    coef = np.polyfit(df["potency_mean"], df["durable_rate_mean"], 1)
    xs = np.linspace(df["potency_mean"].min(), df["potency_mean"].max(), 100)
    ax.plot(xs, coef[0] * xs + coef[1], color="black", label="Linear fit")
    ax.set_xlabel("Potency score (a.u.)")
    ax.set_ylabel("Durability rate")
    ax.set_title("Potency vs Durability")
    ax.legend()
    fig.text(0.5, -0.02, f"Caption: {caption}", ha="center", fontsize=9)
    save_pdf(fig, output_path)


def plot_h4_frontier(df: pd.DataFrame, output_path: Path, caption: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for idx, (g, grp) in enumerate(df.groupby("g")):
        color = PALETTE[idx % len(PALETTE)]
        if "std" in grp.columns:
            ax.errorbar(
                grp["lambda"],
                grp["mean"],
                yerr=grp["std"],
                fmt="o",
                label=f"g={g}",
                capsize=3,
                color=color,
            )
        else:
            ax.scatter(grp["lambda"], grp["utility"], label=f"g={g}", alpha=0.7, color=color)
    ax.set_xlabel("Lambda (risk penalty)")
    ax.set_ylabel("Utility (a.u.)")
    ax.legend()
    ax.set_title("Risk-Benefit Frontier")
    fig.text(0.5, -0.02, f"Caption: {caption}", ha="center", fontsize=9)
    save_pdf(fig, output_path)
