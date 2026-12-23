"""Klasik ML ve BERT sonuçlarını karşılaştıran grafikleri ve özet CSV'yi üretir."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FIGURES_DIR


sns.set_theme(style="whitegrid", palette="viridis")


def _load():
    cls_path = FIGURES_DIR / "classical_summary.csv"
    bert_path = FIGURES_DIR / "bert_summary.csv"
    cls = pd.read_csv(cls_path)
    bert = pd.read_csv(bert_path)
    # Sütun adlarını normalize et
    cls_norm = pd.DataFrame({
        "task": cls["task"],
        "model": "Klasik ML (" + cls["best_model"] + ")",
        "accuracy": cls["test_accuracy"],
        "macro_f1": cls["test_macro_f1"],
        "weighted_f1": cls["test_weighted_f1"],
    })
    bert_norm = pd.DataFrame({
        "task": bert["task"],
        "model": "BERT",
        "accuracy": bert["accuracy"],
        "macro_f1": bert["macro_f1"],
        "weighted_f1": bert["weighted_f1"],
    })
    return pd.concat([cls_norm, bert_norm], ignore_index=True)


def comparison_bar(df: pd.DataFrame, metric: str, title: str, filename: str):
    fig, ax = plt.subplots(figsize=(11, 5))
    pivot = df.pivot_table(index="task", columns="model", values=metric)
    pivot = pivot.reindex(["intent", "emotion", "sarcasm", "diagnosis_stage", "speaker"])
    pivot.plot(kind="bar", ax=ax, colormap="viridis", width=0.7, edgecolor="black")
    ax.set_title(title, fontsize=13)
    ax.set_ylabel(metric)
    ax.set_xlabel("Görev")
    ax.set_ylim(0, 1)
    ax.legend(title="Model", loc="upper right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=9, padding=3)
    plt.xticks(rotation=0)
    fig.tight_layout()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main():
    df = _load()
    print(df.to_string(index=False))

    comparison_bar(df, "accuracy", "Klasik ML vs BERT — Test Accuracy", "compare_accuracy.png")
    comparison_bar(df, "macro_f1", "Klasik ML vs BERT — Test Macro F1", "compare_macro_f1.png")
    comparison_bar(df, "weighted_f1", "Klasik ML vs BERT — Test Weighted F1", "compare_weighted_f1.png")

    # Tek sayfa özet tablosu olarak PNG
    pivot_acc = df.pivot_table(index="task", columns="model", values="accuracy").reindex(
        ["intent", "emotion", "sarcasm", "diagnosis_stage", "speaker"]
    )
    pivot_f1 = df.pivot_table(index="task", columns="model", values="macro_f1").reindex(
        ["intent", "emotion", "sarcasm", "diagnosis_stage", "speaker"]
    )

    # Özet CSV
    out = df.pivot_table(index="task", columns="model",
                         values=["accuracy", "macro_f1", "weighted_f1"])
    out.to_csv(FIGURES_DIR / "comparison_table.csv")
    print(f"\nKaydedildi: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
