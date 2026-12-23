"""EDA: veri seti istatistiklerini ve grafikleri üretir."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from wordcloud import WordCloud

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FIGURES_DIR, TASKS
from src.data_loader import load_processed
from src.preprocessing import clean_text


sns.set_theme(style="whitegrid", palette="viridis")


def _save(fig, name: str):
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_season_distribution(df: pd.DataFrame):
    counts = df.groupby("season").size().reset_index(name="n")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=counts, x="season", y="n", ax=ax, hue="season", legend=False)
    ax.set_title("Sezon Başına Satır Sayısı")
    ax.set_xlabel("Sezon")
    ax.set_ylabel("Diyalog Satır Sayısı")
    for i, v in enumerate(counts["n"]):
        ax.text(i, v + 10, str(v), ha="center", fontsize=9)
    _save(fig, "eda_season_distribution.png")


def plot_speaker_counts(df: pd.DataFrame):
    top = df["speaker_label"].value_counts().head(11)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=top.index, y=top.values, ax=ax, hue=top.index, legend=False)
    ax.set_title("En Sık Konuşan Karakterler")
    ax.set_xlabel("Karakter")
    ax.set_ylabel("Diyalog Sayısı")
    plt.xticks(rotation=30, ha="right")
    for i, v in enumerate(top.values):
        ax.text(i, v + 5, str(v), ha="center", fontsize=9)
    _save(fig, "eda_speaker_counts.png")


def plot_label_distributions(df: pd.DataFrame):
    cols = [("intent_label", "Niyet"), ("emotion_label", "Duygu"),
            ("diagnosis_stage_label", "Teşhis Aşaması"), ("sarcasm_label", "Alaycılık"),
            ("speaker_label", "Konuşmacı")]
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    axes = axes.flatten()
    for ax, (col, title) in zip(axes, cols):
        s = df[col].astype(str).value_counts().head(12)
        sns.barplot(x=s.index, y=s.values, ax=ax, hue=s.index, legend=False)
        ax.set_title(f"{title} Dağılımı")
        ax.set_xlabel("")
        ax.set_ylabel("Sayı")
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(35)
            lbl.set_ha("right")
    axes[-1].axis("off")
    fig.suptitle("Normalize Edilmiş Etiket Dağılımları", fontsize=14)
    fig.tight_layout()
    _save(fig, "eda_label_distributions.png")


def plot_text_length(df: pd.DataFrame):
    lengths = df["text"].astype(str).str.len()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(lengths, bins=40, ax=ax, color="#3b82f6")
    ax.set_title("Diyalog Uzunluğu Dağılımı (karakter)")
    ax.set_xlabel("Karakter Sayısı")
    ax.set_ylabel("Frekans")
    ax.axvline(lengths.median(), color="red", linestyle="--", label=f"Medyan={int(lengths.median())}")
    ax.legend()
    _save(fig, "eda_text_length.png")


def plot_emotion_by_season(df: pd.DataFrame):
    top_emotions = df["emotion_label"].value_counts().head(6).index.tolist()
    sub = df[df["emotion_label"].isin(top_emotions)]
    ct = pd.crosstab(sub["season"], sub["emotion_label"], normalize="index")
    fig, ax = plt.subplots(figsize=(10, 5))
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="Set2")
    ax.set_title("Sezon Başına Duygu Dağılımı (oran)")
    ax.set_xlabel("Sezon")
    ax.set_ylabel("Oran")
    ax.legend(title="Duygu", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.xticks(rotation=0)
    _save(fig, "eda_emotion_by_season.png")


def plot_wordclouds(df: pd.DataFrame):
    # Genel wordcloud
    all_text = " ".join(clean_text(t) for t in df["text"].astype(str))
    wc = WordCloud(width=1200, height=600, background_color="white",
                   colormap="viridis", max_words=120, collocations=False).generate(all_text)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Tüm Karakterler — En Sık Kelimeler")
    _save(fig, "eda_wordcloud_all.png")

    # Sadece House'un wordcloud'u
    house_text = " ".join(clean_text(t) for t in
                          df.loc[df["speaker_label"] == "House", "text"].astype(str))
    if house_text.strip():
        wc = WordCloud(width=1200, height=600, background_color="white",
                       colormap="plasma", max_words=120, collocations=False).generate(house_text)
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title("Dr. House — En Sık Kelimeler")
        _save(fig, "eda_wordcloud_house.png")


def entity_type_distribution(df: pd.DataFrame):
    counter = Counter()
    for ents in df["entities"]:
        if isinstance(ents, list):
            for e in ents:
                t = e.get("type")
                if t:
                    counter[t] += 1
    s = pd.Series(counter).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=s.index, y=s.values, ax=ax, hue=s.index, legend=False)
    ax.set_title("Tıbbi Varlık (Entity) Türleri")
    ax.set_xlabel("Tür")
    ax.set_ylabel("Sayı")
    for i, v in enumerate(s.values):
        ax.text(i, v + 5, str(v), ha="center", fontsize=9)
    _save(fig, "eda_entity_types.png")


def dataset_summary(df: pd.DataFrame) -> dict:
    summary = {
        "total_rows": int(len(df)),
        "seasons": int(df["season"].nunique()),
        "episodes": int(df["episode_id"].nunique()),
        "speakers_after_normalize": int(df["speaker_label"].nunique()),
        "avg_text_length": float(df["text"].astype(str).str.len().mean()),
        "median_text_length": float(df["text"].astype(str).str.len().median()),
        "sarcasm_positive_rate": float((df["sarcasm_label"] == 1).mean()),
        "top_speaker": str(df["speaker_label"].value_counts().index[0]),
        "entity_count": int(sum(len(e) if isinstance(e, list) else 0 for e in df["entities"])),
    }
    return summary


def main():
    train = load_processed("train")
    val = load_processed("val")
    test = load_processed("test")

    # EDA'yı tam clean set üzerinden yap
    full = pd.concat([train, val, test], ignore_index=True)

    summary = dataset_summary(full)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(FIGURES_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_season_distribution(full)
    plot_speaker_counts(full)
    plot_label_distributions(full)
    plot_text_length(full)
    plot_emotion_by_season(full)
    plot_wordclouds(full)
    entity_type_distribution(full)

    print(f"\nTüm grafikler {FIGURES_DIR} altına kaydedildi.")


if __name__ == "__main__":
    main()
