"""Türkçe BERT fine-tuning: tüm sınıflandırma görevleri için."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer,
    Trainer, TrainingArguments, DataCollatorWithPadding, EarlyStoppingCallback,
)

from src.config import BERT_CONFIG, BERT_DIR, BERT_MODEL_NAME, FIGURES_DIR, SEED
from src.data_loader import load_processed
from src.evaluation import compute_metrics, save_confusion_matrix, save_classification_report


os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


TASK_LABEL_COL = {
    "intent": "intent_label",
    "emotion": "emotion_label",
    "sarcasm": "sarcasm_label",
    "diagnosis_stage": "diagnosis_stage_label",
    "speaker": "speaker_label",
}


def _build_dataset(df: pd.DataFrame, task: str, tokenizer, le: LabelEncoder) -> Dataset:
    col = TASK_LABEL_COL[task]
    texts = df["text"].astype(str).tolist()
    labels = df[col].astype(str).tolist() if task != "sarcasm" else df[col].astype(int).astype(str).tolist()
    y = le.transform(labels)
    enc = tokenizer(texts, truncation=True, max_length=BERT_CONFIG["max_length"], padding=False)
    enc["labels"] = y
    return Dataset.from_dict(enc)


def train_bert_task(task: str, epochs: int | None = None,
                    batch_size: int | None = None) -> dict:
    epochs = epochs or BERT_CONFIG["epochs"]
    batch_size = batch_size or BERT_CONFIG["batch_size"]

    train_df = load_processed("train")
    val_df = load_processed("val")
    test_df = load_processed("test")

    col = TASK_LABEL_COL[task]
    # Tüm etiketleri fit et
    train_labels = train_df[col].astype(str).tolist() if task != "sarcasm" else train_df[col].astype(int).astype(str).tolist()
    val_labels = val_df[col].astype(str).tolist() if task != "sarcasm" else val_df[col].astype(int).astype(str).tolist()
    test_labels = test_df[col].astype(str).tolist() if task != "sarcasm" else test_df[col].astype(int).astype(str).tolist()
    le = LabelEncoder()
    le.fit(train_labels + val_labels + test_labels)
    num_labels = len(le.classes_)
    id2label = {i: c for i, c in enumerate(le.classes_)}
    label2id = {c: i for i, c in id2label.items()}

    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_MODEL_NAME, num_labels=num_labels,
        id2label=id2label, label2id=label2id,
    )

    train_ds = _build_dataset(train_df, task, tokenizer, le)
    val_ds = _build_dataset(val_df, task, tokenizer, le)
    test_ds = _build_dataset(test_df, task, tokenizer, le)

    collator = DataCollatorWithPadding(tokenizer)

    output_dir = BERT_DIR / task
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    use_fp16 = torch.cuda.is_available()

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=BERT_CONFIG["learning_rate"],
        weight_decay=BERT_CONFIG["weight_decay"],
        warmup_steps=BERT_CONFIG["warmup_steps"],
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        fp16=use_fp16,
        seed=SEED,
        disable_tqdm=False,
    )

    def hf_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return compute_metrics(labels, preds)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=hf_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    t0 = time.time()
    trainer.train()
    dt = time.time() - t0

    # Test değerlendirmesi
    test_out = trainer.predict(test_ds)
    preds = np.argmax(test_out.predictions, axis=-1)
    y_true = test_out.label_ids

    metrics = compute_metrics(y_true, preds)
    metrics["train_seconds"] = round(dt, 2)
    metrics["epochs"] = epochs

    # Etiket adlarına çevir
    y_true_names = le.inverse_transform(y_true)
    y_pred_names = le.inverse_transform(preds)

    labels_list = sorted(list(set(y_true_names).union(set(y_pred_names))))
    save_confusion_matrix(
        y_true_names, y_pred_names, labels_list,
        title=f"BERT — {task} (test)",
        filename=f"cm_bert_{task}.png",
    )
    save_classification_report(
        y_true_names, y_pred_names, labels_list,
        filename=f"report_bert_{task}.json",
    )

    # Sadece final modeli kaydet (intermediate checkpoint'leri sil)
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    # Etiket encoder'ı JSON olarak
    with open(final_dir / "label_encoder.json", "w", encoding="utf-8") as f:
        json.dump({"classes": le.classes_.tolist()}, f, ensure_ascii=False, indent=2)

    # Ara checkpoint'leri temizle
    for sub in output_dir.iterdir():
        if sub.is_dir() and sub.name.startswith("checkpoint-"):
            shutil.rmtree(sub)

    print(f"[BERT/{task}] test: acc={metrics['accuracy']:.3f}, "
          f"macro_f1={metrics['macro_f1']:.3f}  ({dt/60:.1f} min)")

    return {"task": task, "model": "bert", **metrics}


def train_all(tasks: list[str] | None = None, epochs: int | None = None) -> pd.DataFrame:
    if tasks is None:
        tasks = list(TASK_LABEL_COL.keys())

    records = []
    for task in tasks:
        rec = train_bert_task(task, epochs=epochs)
        records.append(rec)

    df = pd.DataFrame(records)
    df.to_csv(FIGURES_DIR / "bert_summary.csv", index=False)
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default=None,
                        help="Tek bir görev eğit (boş bırakılırsa tümü)")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    if args.task:
        rec = train_bert_task(args.task, epochs=args.epochs)
        print(json.dumps(rec, ensure_ascii=False, indent=2))
    else:
        df = train_all(epochs=args.epochs)
        print("\n--- BERT Özeti ---")
        print(df.to_string(index=False))
