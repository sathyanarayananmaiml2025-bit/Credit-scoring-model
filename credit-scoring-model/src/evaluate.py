"""Metric computation and chart generation."""
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")  # headless backend: safe for servers and Streamlit
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)

from src import config

METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
sns.set_theme(style="whitegrid")


def compute_metrics(y_true, y_pred, y_proba) -> Dict[str, float]:
    """Return the five required metrics as a dict of floats."""
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_proba)),
    }


def plot_metric_comparison(metrics_df: pd.DataFrame):
    """Grouped bar chart comparing all models on all metrics."""
    fig, ax = plt.subplots(figsize=(10, 5))
    melted = metrics_df.reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score")
    sns.barplot(data=melted, x="Metric", y="Score", hue="Model", ax=ax, palette="viridis")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    fig.tight_layout()
    return fig


def plot_roc_curves(roc_data: Dict[str, Dict[str, list]]):
    """ROC curves for all models. roc_data[model] = {fpr, tpr, auc}."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, d in roc_data.items():
        ax.plot(d["fpr"], d["tpr"], lw=2, label=f"{name} (AUC = {d['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm, title: str):
    """Heatmap of one confusion matrix."""
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        np.array(cm), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
        xticklabels=["Creditworthy", "Default"], yticklabels=["Creditworthy", "Default"],
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_feature_importance(importance: pd.Series, title: str, top_n: int = 12):
    """Horizontal bar chart of the top-N most important features."""
    top = importance.sort_values(ascending=False).head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top.values, color=sns.color_palette("viridis", len(top)))
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    return fig


def plot_class_distribution(df: pd.DataFrame):
    """Bar chart of creditworthy vs default counts."""
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[config.TARGET].map({0: "Creditworthy", 1: "Default"}).value_counts()
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette=["#2a9d8f", "#e76f51"], hue=counts.index, legend=False)
    ax.set_title("Target Class Distribution", fontweight="bold")
    ax.set_ylabel("Applicants")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame):
    """Correlation heatmap of numeric features and the target."""
    cols = config.RAW_NUMERIC + ["loan_to_income", "interest_burden", config.TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Heatmap", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_default_rate_by(df: pd.DataFrame, column: str):
    """Default rate (%) per category of a categorical column."""
    rate = df.groupby(column)[config.TARGET].mean().mul(100).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=rate.index, y=rate.values, ax=ax, palette="rocket", hue=rate.index, legend=False)
    ax.set_ylabel("Default rate (%)")
    ax.set_title(f"Default Rate by {column}", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_probability_gauge(prob_default: float):
    """Horizontal gauge showing the probability of default."""
    fig, ax = plt.subplots(figsize=(6, 1.4))
    ax.barh([0], [1], color="#e9ecef", height=0.5)
    color = "#2a9d8f" if prob_default < 0.25 else "#e9c46a" if prob_default < config.DECISION_THRESHOLD else "#e76f51"
    ax.barh([0], [prob_default], color=color, height=0.5)
    ax.axvline(config.DECISION_THRESHOLD, color="black", ls="--", lw=1)
    ax.text(prob_default, 0.38, f"{prob_default:.1%}", ha="center", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.4, 0.6)
    ax.set_yticks([])
    ax.set_xlabel("Probability of default")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig


def save_figure(fig, filename: str) -> Path:
    """Save a figure into reports/figures and close it."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = config.FIGURES_DIR / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def roc_points(y_true, y_proba) -> Dict[str, list]:
    """Return ROC curve points in a JSON-serialisable form."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return {
        "fpr": fpr.tolist(), "tpr": tpr.tolist(),
        "auc": float(roc_auc_score(y_true, y_proba)),
    }


def confusion_as_list(y_true, y_pred) -> list:
    return confusion_matrix(y_true, y_pred).tolist()
