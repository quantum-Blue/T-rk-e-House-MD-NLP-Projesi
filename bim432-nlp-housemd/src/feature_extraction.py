"""TF-IDF ve özellik çıkarımı."""
from __future__ import annotations

import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from src.config import TFIDF_CONFIG, CLASSICAL_DIR


def build_word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=TFIDF_CONFIG["ngram_range"],
        max_features=TFIDF_CONFIG["max_features"],
        min_df=TFIDF_CONFIG["min_df"],
        max_df=TFIDF_CONFIG["max_df"],
        sublinear_tf=TFIDF_CONFIG["sublinear_tf"],
    )


def build_char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=15000,
        min_df=2,
        sublinear_tf=True,
    )


def build_combined_vectorizer() -> FeatureUnion:
    return FeatureUnion([
        ("word", build_word_vectorizer()),
        ("char", build_char_vectorizer()),
    ])


def save_vectorizer(vec, name: str = "tfidf") -> Path:
    path = CLASSICAL_DIR / f"{name}.joblib"
    joblib.dump(vec, path)
    return path


def load_vectorizer(name: str = "tfidf") -> object:
    return joblib.load(CLASSICAL_DIR / f"{name}.joblib")
