"""Dr. House tarzı retrieval chatbot."""
from __future__ import annotations

import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import CLASSICAL_DIR
from src.data_loader import load_processed
from src.preprocessing import clean_text


HOUSE_INTROS_ALAYCI = [
    "Herkes yalan söyler. Özellikle hastalar.",
    "Teşhis koymak dedektiflik yapmaktır, kahve tutkusu değil.",
    "Semptomlar yalan söylemez — insanlar söyler.",
    "Kolay cevap varsa, yanlış cevaptır.",
]
HOUSE_INTROS_CIDDI = [
    "Tamam, odaklanalım.",
    "Bunu ciddiye alalım.",
    "Zaman kaybediyoruz, doğru soruları sormalıyız.",
]


class HouseBot:
    """TF-IDF + cosine similarity ile House replikleri getir."""

    def __init__(self, speaker: str = "House", top_k: int = 3, seed: int = 42):
        self.top_k = top_k
        self.random = random.Random(seed)

        df = load_processed("train")
        self.lines = df[df["speaker_label"] == speaker].reset_index(drop=True)
        if len(self.lines) == 0:
            self.lines = df.reset_index(drop=True)
        self.texts = self.lines["text"].astype(str).tolist()
        self.cleaned = [clean_text(t) for t in self.texts]

        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=15000)
        self.matrix = self.vec.fit_transform(self.cleaned)

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or self.top_k
        q = clean_text(query)
        if not q:
            return []
        qv = self.vec.transform([q])
        sims = cosine_similarity(qv, self.matrix)[0]
        idx = np.argsort(-sims)[:max(k, 10)]
        # Çeşitlilik için benzerlik > 0 olanlardan seç
        valid = [i for i in idx if sims[i] > 0][:k]
        out = []
        for i in valid:
            row = self.lines.iloc[i]
            out.append({
                "text": row["text"],
                "similarity": float(sims[i]),
                "episode": f"S{row['season']}E{row['episode']}",
                "emotion": row.get("emotion_label", ""),
                "sarcasm": int(row.get("sarcasm_label", 0)),
            })
        return out

    def respond(self, user_message: str, sarcasm_hint: int = 1) -> dict:
        """Kullanıcı mesajına House tarzı yanıt üret (retrieval + template)."""
        matches = self.retrieve(user_message, top_k=5)
        if not matches:
            return {
                "reply": "Bu vakada söyleyecek bir şeyim yok. Daha fazla semptom getir.",
                "matches": [],
            }

        # Alaycılık ipucu varsa sarcastic reply'ları tercih et
        if sarcasm_hint >= 1:
            preferred = [m for m in matches if m["sarcasm"] == 1]
            if not preferred:
                preferred = matches
        else:
            preferred = matches

        chosen = preferred[0]
        intro_pool = HOUSE_INTROS_ALAYCI if sarcasm_hint >= 1 else HOUSE_INTROS_CIDDI
        intro = self.random.choice(intro_pool)

        reply = f"{intro}\n\n> {chosen['text']}\n\n(Referans: {chosen['episode']})"
        return {
            "reply": reply,
            "matches": matches,
        }

    def save(self, path: Path = CLASSICAL_DIR / "house_bot.joblib") -> Path:
        joblib.dump({"vec": self.vec, "matrix": self.matrix,
                     "lines": self.lines, "texts": self.texts}, path)
        return path


if __name__ == "__main__":
    bot = HouseBot()
    bot.save()
    for q in [
        "Hastamın başı ağrıyor ve nöbet geçiriyor.",
        "Bu bir kanser olabilir mi?",
        "İlk hipotezimiz ne?",
    ]:
        print(f"\nKullanıcı: {q}")
        out = bot.respond(q, sarcasm_hint=1)
        print(out["reply"])
