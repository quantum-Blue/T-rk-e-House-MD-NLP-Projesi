"""Merkezi konfigürasyon: yollar, etiket sözlükleri, model ayarları."""
from pathlib import Path

# --- Yollar ---
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
CLASSICAL_DIR = MODELS_DIR / "classical"
BERT_DIR = MODELS_DIR / "bert"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_XLSX = RAW_DIR / "Last_HouseMD_DataSet.xlsx"

for d in (PROCESSED_DIR, CLASSICAL_DIR, BERT_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Rastgelelik ---
SEED = 42

# --- Görev etiketleri (normalize edilmiş, top-N) ---
INTENT_LABELS = [
    "açıklama", "hipotez", "soru", "talimat", "tanı",
    "tedavi", "değerlendirme", "şaka", "diğer",
]

EMOTION_LABELS = [
    "nötr", "ciddi", "alaycı", "endişeli", "analitik",
    "kararlı", "panik", "şaşkın", "diğer",
]

DIAGNOSIS_STAGE_LABELS = [
    "değerlendirme", "hipotez", "test", "tedavi",
    "yok", "kesin_tanı", "ayırıcı_tanı", "diğer",
]

SPEAKER_LABELS = [
    "House", "Foreman", "Chase", "Cameron", "Taub",
    "Thirteen", "Wilson", "Cuddy", "Kutner", "Masters", "Diğer",
]

SARCASM_LABELS = ["değil", "alaycı"]  # 0, 1

NER_TAGS = ["O", "B-Symptom", "I-Symptom", "B-Test", "I-Test",
            "B-Drug", "I-Drug", "B-Procedure", "I-Procedure",
            "B-Disease", "I-Disease"]

# --- Etiket normalizasyon sözlükleri ---
INTENT_NORMALIZE = {
    "açıklama": "açıklama", "aciklama": "açıklama",
    "hipotez": "hipotez", "soru": "soru", "talimat": "talimat",
    "tanı": "tanı", "tani": "tanı", "teşhis": "tanı",
    "tedavi": "tedavi",
    "değerlendirme": "değerlendirme", "gozlem": "değerlendirme",
    "gözlem": "değerlendirme", "durum değerlendirme": "değerlendirme",
    "şaka": "şaka", "saka": "şaka",
}

EMOTION_NORMALIZE = {
    "nötr": "nötr", "notr": "nötr", "tarafsız": "nötr", "sakin": "nötr",
    "ciddi": "ciddi",
    "alaycı": "alaycı", "alayci": "alaycı", "ironik": "alaycı",
    "endişe": "endişeli", "endişeli": "endişeli", "endiseli": "endişeli",
    "kaygı": "endişeli", "korku": "endişeli",
    "analitik": "analitik", "düşünceli": "analitik", "dusunceli": "analitik",
    "kararlı": "kararlı", "kararli": "kararlı", "emin": "kararlı",
    "panik": "panik", "acil": "panik",
    "şaşkın": "şaşkın", "saskin": "şaşkın", "şaşırmış": "şaşkın",
}

DIAG_STAGE_NORMALIZE = {
    "değerlendirme": "değerlendirme", "degerlendirme": "değerlendirme",
    "hipotez": "hipotez",
    "test": "test",
    "tedavi": "tedavi", "tedavi_planı": "tedavi",
    "yok": "yok", "none": "yok",
    "kesin_tanı": "kesin_tanı", "kesin tani": "kesin_tanı",
    "tanı": "kesin_tanı", "tani": "kesin_tanı",
    "teşhis": "kesin_tanı", "teshis": "kesin_tanı",
    "ayırıcı_tanı": "ayırıcı_tanı", "ayırıcı tanı": "ayırıcı_tanı",
    "ayirici tani": "ayırıcı_tanı",
}

SPEAKER_NORMALIZE = {
    # House varyantları
    "house": "House", "dr. house": "House", "dr house": "House",
    "dr.house": "House", "gregory house": "House",
    # Wilson
    "wilson": "Wilson", "dr. wilson": "Wilson", "dr wilson": "Wilson",
    "james wilson": "Wilson",
    # Cuddy
    "cuddy": "Cuddy", "dr. cuddy": "Cuddy", "dr cuddy": "Cuddy",
    "lisa cuddy": "Cuddy",
    # Foreman
    "foreman": "Foreman", "dr. foreman": "Foreman", "dr foreman": "Foreman",
    "eric foreman": "Foreman",
    # Chase
    "chase": "Chase", "dr. chase": "Chase", "dr chase": "Chase",
    "robert chase": "Chase",
    # Cameron
    "cameron": "Cameron", "dr. cameron": "Cameron", "dr cameron": "Cameron",
    "allison cameron": "Cameron",
    # Taub
    "taub": "Taub", "dr. taub": "Taub", "dr taub": "Taub",
    # Thirteen
    "thirteen": "Thirteen", "13": "Thirteen", "hadley": "Thirteen",
    "remy hadley": "Thirteen", "dr. hadley": "Thirteen",
    # Kutner
    "kutner": "Kutner", "dr. kutner": "Kutner", "lawrence kutner": "Kutner",
    # Masters
    "masters": "Masters", "dr. masters": "Masters",
    "martha masters": "Masters",
}

# --- Model ayarları ---
BERT_MODEL_NAME = "dbmdz/bert-base-turkish-cased"

BERT_CONFIG = {
    "max_length": 128,
    "batch_size": 16,
    "epochs": 3,
    "learning_rate": 2e-5,
    "warmup_steps": 100,
    "weight_decay": 0.01,
}

TFIDF_CONFIG = {
    "max_features": 20000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
}

# --- Görev tanımları ---
TASKS = {
    "intent": {
        "column": "Intent",
        "labels": INTENT_LABELS,
        "normalize": INTENT_NORMALIZE,
        "description": "Konuşma niyeti sınıflandırma",
    },
    "emotion": {
        "column": "Emotion",
        "labels": EMOTION_LABELS,
        "normalize": EMOTION_NORMALIZE,
        "description": "Duygu sınıflandırma",
    },
    "sarcasm": {
        "column": "Sarcasm",
        "labels": SARCASM_LABELS,
        "normalize": None,
        "description": "Alaycılık tespiti (binary)",
    },
    "diagnosis_stage": {
        "column": "diagnosis_stage",
        "labels": DIAGNOSIS_STAGE_LABELS,
        "normalize": DIAG_STAGE_NORMALIZE,
        "description": "Teşhis aşaması sınıflandırma",
    },
    "speaker": {
        "column": "speaker",
        "labels": SPEAKER_LABELS,
        "normalize": SPEAKER_NORMALIZE,
        "description": "Konuşmacı (karakter) tespiti",
    },
}
