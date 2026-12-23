"""Klasik ML: TF-IDF + LogReg/LinearSVC/RandomForest çok görevli eğitim."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import CLASSICAL_DIR, FIGURES_DIR, SEED, TASKS
from src.data_loader import load_processed
from src.evaluation import (
    compute_metrics, save_confusion_matrix, save_classification_report,
)
from src.feature_extraction import build_combined_vectorizer
from src.preprocessing import clean_text


TASK_LABEL_COL = {
    "intent": "intent_label",
    "emotion": "emotion_label",
    "sarcasm": "sarcasm_label",
    "diagnosis_stage": "diagnosis_stage_label",
    "speaker": "speaker_label",
}


def _prepare_xy(df: pd.DataFrame, task: str) -> tuple[list[str], np.ndarray]:
    col = TASK_LABEL_COL[task]
    texts = [clean_text(t) for t in df["text"].astype(str)]
    labels = df[col].astype(str).values if task != "sarcasm" else df[col].astype(int).astype(str).values
    return texts, labels


def build_pipeline(model_name: str, seed: int = SEED) -> Pipeline:
    vec = build_combined_vectorizer()
    if model_name == "logreg":
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced",
                                 random_state=seed, n_jobs=-1)
    elif model_name == "svm":
        clf = LinearSVC(C=1.0, class_weight="balanced", random_state=seed)
    elif model_name == "rf":
        clf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                     random_state=seed, n_jobs=-1)
    else:
        raise ValueError(f"Bilinmeyen model: {model_name}")
    return Pipeline([("features", vec), ("clf", clf)])


def train_task(task: str, models: list[str] | None = None) -> dict:
    """Bir görev için birden fazla model eğit, en iyiyi (macro_f1) kaydet."""
    if models is None:
        models = ["logreg", "svm", "rf"]

    train_df = load_processed("train")
    val_df = load_processed("val")
    test_df = load_processed("test")

    X_train, y_train = _prepare_xy(train_df, task)
    X_val, y_val = _prepare_xy(val_df, task)
    X_test, y_test = _prepare_xy(test_df, task)

    results = []
    best = {"model": None, "macro_f1": -1.0, "pipeline": None}

    for m in models:
        t0 = time.time()
        pipe = build_pipeline(m)
        pipe.fit(X_train, y_train)
        dt = time.time() - t0

        y_val_pred = pipe.predict(X_val)
        val_metrics = compute_metrics(y_val, y_val_pred)

        y_test_pred = pipe.predict(X_test)
        test_metrics = compute_metrics(y_test, y_test_pred)

        rec = {
            "task": task, "model": m,
            "train_seconds": round(dt, 2),
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        }
        results.append(rec)
        print(f"[{task}] {m}: val F1 macro={val_metrics['macro_f1']:.3f}, "
              f"test F1 macro={test_metrics['macro_f1']:.3f}, "
              f"accuracy={test_metrics['accuracy']:.3f}  ({dt:.1f}s)")

        if val_metrics["macro_f1"] > best["macro_f1"]:
            best = {"model": m, "macro_f1": val_metrics["macro_f1"],
                    "pipeline": pipe, "y_test_pred": y_test_pred,
                    "y_test": y_test, "test_metrics": test_metrics}

    # En iyi modeli kaydet
    out_path = CLASSICAL_DIR / f"{task}.joblib"
    joblib.dump(best["pipeline"], out_path)

    labels_list = sorted(list(set(best["y_test"]).union(set(best["y_test_pred"]))))
    save_confusion_matrix(
        best["y_test"], best["y_test_pred"], labels_list,
        title=f"Klasik ML ({best['model']}) — {task} (test)",
        filename=f"cm_classical_{task}.png",
    )
    save_classification_report(
        best["y_test"], best["y_test_pred"], labels_list,
        filename=f"report_classical_{task}.json",
    )

    return {"task": task, "best_model": best["model"], "saved_to": str(out_path),
            "results": results, "best_test_metrics": best["test_metrics"]}


def train_all(tasks: list[str] | None = None) -> pd.DataFrame:
    """Tüm görevler için klasik modelleri eğit."""
    if tasks is None:
        tasks = list(TASK_LABEL_COL.keys())
    all_results = []
    summary = []
    for task in tasks:
        out = train_task(task)
        all_results.extend(out["results"])
        summary.append({
            "task": task,
            "best_model": out["best_model"],
            **{f"test_{k}": v for k, v in out["best_test_metrics"].items()},
        })

    df_all = pd.DataFrame(all_results)
    df_all.to_csv(FIGURES_DIR / "classical_all_results.csv", index=False)

    df_summary = pd.DataFrame(summary)
    df_summary.to_csv(FIGURES_DIR / "classical_summary.csv", index=False)
    return df_summary


if __name__ == "__main__":
    summary = train_all()
    print("\n--- Klasik ML Özeti ---")
    print(summary.to_string(index=False))
