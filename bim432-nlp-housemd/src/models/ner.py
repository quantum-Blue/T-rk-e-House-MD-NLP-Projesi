"""Tıbbi NER: rule-based (sözlük) baseline + opsiyonel BERT token classification."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd

from src.config import CLASSICAL_DIR, FIGURES_DIR
from src.data_loader import load_processed


ENTITY_TYPES = ["Symptom", "Test", "Drug", "Procedure", "Disease", "Organ"]


def build_entity_dictionary(train_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """medical_entities kolonundan sözlük çıkar (tip bazlı)."""
    dictionary = {t: Counter() for t in ENTITY_TYPES}
    for row in train_df["entities"]:
        if not isinstance(row, list):
            continue
        for ent in row:
            t = ent.get("type")
            tx = ent.get("text", "").strip().lower()
            if t in dictionary and tx:
                dictionary[t][tx] += 1
    # min frekans 1 ile tut (özel tıbbi terimler az olabilir)
    return {k: dict(v) for k, v in dictionary.items()}


def _pattern_for_term(term: str) -> re.Pattern:
    """Türkçe-duyarsız kelime sınırı pattern'i."""
    escaped = re.escape(term)
    return re.compile(r"(?<!\w)" + escaped + r"(?!\w)", re.IGNORECASE)


class RuleBasedNER:
    """Sözlük tabanlı NER (training set'ten çıkarılan terimlerle)."""

    def __init__(self, dictionary: dict[str, dict[str, int]]):
        self.dictionary = dictionary
        # Her tip için (terim, pattern) listesi, uzunluğa göre sırala (uzun eşleşmeler önce)
        self._patterns: dict[str, list[tuple[str, re.Pattern]]] = {}
        for t, terms in dictionary.items():
            pairs = [(term, _pattern_for_term(term))
                     for term in sorted(terms.keys(), key=len, reverse=True)]
            self._patterns[t] = pairs

    def extract(self, text: str) -> list[dict]:
        if not isinstance(text, str) or not text.strip():
            return []
        found = []
        used_spans = []

        def overlaps(s, e):
            return any(not (e <= a or s >= b) for a, b in used_spans)

        for t in ENTITY_TYPES:
            for term, pat in self._patterns.get(t, []):
                for m in pat.finditer(text):
                    s, e = m.span()
                    if overlaps(s, e):
                        continue
                    used_spans.append((s, e))
                    found.append({"text": text[s:e], "type": t, "start": s, "end": e})
        found.sort(key=lambda x: x["start"])
        return found

    def save(self, path: Path = CLASSICAL_DIR / "ner_rules.joblib") -> Path:
        joblib.dump(self.dictionary, path)
        return path

    @classmethod
    def load(cls, path: Path = CLASSICAL_DIR / "ner_rules.joblib") -> "RuleBasedNER":
        return cls(joblib.load(path))


def evaluate_ner(model: RuleBasedNER, df: pd.DataFrame) -> dict:
    """Sözlük tabanlı NER'i test set'inde tipe-duyarsız eşleşme ile değerlendir."""
    tp = 0
    fp = 0
    fn = 0
    for _, row in df.iterrows():
        text = str(row["text"])
        gold = row["entities"] if isinstance(row["entities"], list) else []
        pred = model.extract(text)

        gold_set = {(e["text"].lower().strip(), e["type"]) for e in gold
                    if e.get("type") in ENTITY_TYPES}
        pred_set = {(e["text"].lower().strip(), e["type"]) for e in pred}

        tp += len(gold_set & pred_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn}


def train_and_evaluate() -> dict:
    train = load_processed("train")
    test = load_processed("test")

    dictionary = build_entity_dictionary(train)
    print("--- Sözlük boyutları ---")
    for t in ENTITY_TYPES:
        print(f"  {t}: {len(dictionary.get(t, {}))} terim")

    model = RuleBasedNER(dictionary)
    model.save()

    metrics = evaluate_ner(model, test)
    print(f"\n--- NER (sözlük) Test Metrikleri ---")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    with open(FIGURES_DIR / "ner_rule_based.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics,
                   "dict_sizes": {t: len(dictionary.get(t, {})) for t in ENTITY_TYPES}},
                  f, ensure_ascii=False, indent=2)

    return metrics


if __name__ == "__main__":
    train_and_evaluate()
