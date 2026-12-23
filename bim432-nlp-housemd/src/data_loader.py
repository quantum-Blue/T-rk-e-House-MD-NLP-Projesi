"""House MD veri setini yükleme ve etiket normalizasyonu."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    RAW_XLSX, PROCESSED_DIR, SEED, TASKS,
    INTENT_NORMALIZE, EMOTION_NORMALIZE, DIAG_STAGE_NORMALIZE, SPEAKER_NORMALIZE,
    INTENT_LABELS, EMOTION_LABELS, DIAGNOSIS_STAGE_LABELS, SPEAKER_LABELS,
)


def _tr_lower(s: str) -> str:
    """Türkçe-güvenli lowercase (İ→i, I→ı)."""
    if not isinstance(s, str):
        return ""
    return s.replace("İ", "i").replace("I", "ı").lower().strip()


def _normalize_label(value, mapping: dict, allowed: list[str], other: str = "diğer") -> str:
    """Değeri normalize et; izin verilenler arasında değilse `other`'a düş."""
    v = _tr_lower(value)
    if not v:
        return other
    if v in mapping:
        mapped = mapping[v]
    else:
        mapped = v
    if mapped in allowed:
        return mapped
    return other


def _normalize_sarcasm(v) -> int:
    """Sarcasm kolonunu 0/1'e zorla."""
    if pd.isna(v):
        return 0
    s = str(v).strip().lower()
    if s in ("1", "1.0", "evet", "alaycı", "alayci", "ironik", "doğru"):
        return 1
    if s in ("0", "0.0", "hayır", "hayir", "değil", "degil", "yok", ""):
        return 0
    try:
        return int(float(s) >= 0.5)
    except (ValueError, TypeError):
        return 0


def _normalize_speaker(v) -> str:
    if not isinstance(v, str):
        return "Diğer"
    s = _tr_lower(v)
    if s in SPEAKER_NORMALIZE:
        return SPEAKER_NORMALIZE[s]
    # "dr. X" formunu tekrar dene
    stripped = re.sub(r"^(dr\.?\s*)", "", s).strip()
    if stripped in SPEAKER_NORMALIZE:
        return SPEAKER_NORMALIZE[stripped]
    return "Diğer"


def _parse_entities(raw: str) -> list[dict]:
    """medical_entities JSON kolonunu parse et; hata verirse boş liste."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [e for e in parsed if isinstance(e, dict) and "text" in e and "type" in e]
        return []
    except json.JSONDecodeError:
        # Bazı satırlarda tek tırnak kullanılmış olabilir
        try:
            parsed = json.loads(raw.replace("'", '"'))
            if isinstance(parsed, list):
                return [e for e in parsed if isinstance(e, dict) and "text" in e and "type" in e]
            return []
        except json.JSONDecodeError:
            return []


def load_raw(path: Path = RAW_XLSX) -> pd.DataFrame:
    """Ham Excel'i DataFrame olarak yükle."""
    df = pd.read_excel(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def normalize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Tüm etiket kolonlarını normalize et."""
    out = df.copy()
    # Temel temizlik
    out["text"] = out["text"].fillna("").astype(str).str.strip()
    out = out[out["text"].str.len() > 1].reset_index(drop=True)

    # Etiket normalizasyonu
    out["intent_label"] = out["Intent"].apply(
        lambda v: _normalize_label(v, INTENT_NORMALIZE, INTENT_LABELS)
    )
    out["emotion_label"] = out["Emotion"].apply(
        lambda v: _normalize_label(v, EMOTION_NORMALIZE, EMOTION_LABELS)
    )
    out["diagnosis_stage_label"] = out["diagnosis_stage"].apply(
        lambda v: _normalize_label(v, DIAG_STAGE_NORMALIZE, DIAGNOSIS_STAGE_LABELS)
    )
    out["sarcasm_label"] = out["Sarcasm"].apply(_normalize_sarcasm)
    out["speaker_label"] = out["speaker"].apply(_normalize_speaker)

    # Medical entities
    out["entities"] = out["medical_entities"].apply(_parse_entities)

    # Meta
    out["season"] = pd.to_numeric(out["season"], errors="coerce").fillna(0).astype(int)
    out["episode"] = pd.to_numeric(out["episode"], errors="coerce").fillna(0).astype(int)
    out["episode_id"] = out["season"].astype(str) + "x" + out["episode"].astype(str).str.zfill(2)

    return out


def episode_split(df: pd.DataFrame, val_ratio: float = 0.1, test_ratio: float = 0.1,
                  seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Episode-bazlı split (data leakage önlemi — aynı bölüm birden fazla split'e düşmez)."""
    episodes = sorted(df["episode_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(episodes)
    n = len(episodes)
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    test_eps = set(episodes[:n_test])
    val_eps = set(episodes[n_test:n_test + n_val])
    train_eps = set(episodes[n_test + n_val:])

    train = df[df["episode_id"].isin(train_eps)].reset_index(drop=True)
    val = df[df["episode_id"].isin(val_eps)].reset_index(drop=True)
    test = df[df["episode_id"].isin(test_eps)].reset_index(drop=True)
    return train, val, test


def prepare_and_save(save_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tam pipeline: yükle, normalize et, böl, kaydet."""
    raw = load_raw()
    clean = normalize_dataset(raw)
    train, val, test = episode_split(clean)

    save_dir.mkdir(parents=True, exist_ok=True)

    # Entities'i JSON string olarak yaz (CSV uyumlu)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part = part.copy()
        part["entities"] = part["entities"].apply(json.dumps)
        part.to_csv(save_dir / f"{name}.csv", index=False, encoding="utf-8")

    # Tam/temiz set (analitik için)
    full = clean.copy()
    full["entities"] = full["entities"].apply(json.dumps)
    full.to_csv(save_dir / "full_clean.csv", index=False, encoding="utf-8")

    return train, val, test


def load_processed(split: str) -> pd.DataFrame:
    """İşlenmiş CSV'leri yükle."""
    path = PROCESSED_DIR / f"{split}.csv"
    df = pd.read_csv(path)
    df["entities"] = df["entities"].fillna("[]").apply(json.loads)
    return df


if __name__ == "__main__":
    train, val, test = prepare_and_save()
    print(f"Train: {len(train)}  Val: {len(val)}  Test: {len(test)}")
    for task, conf in TASKS.items():
        col = {"intent": "intent_label", "emotion": "emotion_label",
               "sarcasm": "sarcasm_label", "diagnosis_stage": "diagnosis_stage_label",
               "speaker": "speaker_label"}[task]
        print(f"\n[{task}] train dağılımı:")
        print(train[col].value_counts().head(12))
