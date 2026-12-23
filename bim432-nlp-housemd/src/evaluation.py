"""Değerlendirme yardımcıları."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)

from src.config import FIGURES_DIR


def compute_metrics(y_true, y_pred, labels=None) -> dict:
    """Temel sınıflandırma metrikleri."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0, labels=labels)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0, labels=labels)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0, labels=labels)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0, labels=labels)),
    }


def save_confusion_matrix(y_true, y_pred, labels, title: str, filename: str) -> Path:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.7), max(5, len(labels) * 0.6)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, cbar=False, ax=ax)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def save_classification_report(y_true, y_pred, labels, filename: str) -> Path:
    rep = classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True)
    path = FIGURES_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    return path


def save_metrics_table(records: list[dict], filename: str) -> Path:
    """Birden fazla modelin metriklerini tek CSV'de topla."""
    df = pd.DataFrame(records)
    path = FIGURES_DIR / filename
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def plot_comparison_bar(records: list[dict], metric: str, title: str, filename: str) -> Path:
    df = pd.DataFrame(records)
    pivot = df.pivot_table(index="task", columns="model", values=metric)
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot.plot(kind="bar", ax=ax, colormap="viridis")
    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.set_xlabel("Görev")
    ax.set_ylim(0, 1)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8)
    plt.xticks(rotation=0)
    fig.tight_layout()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
