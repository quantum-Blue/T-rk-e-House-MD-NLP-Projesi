"""Türkçe metin ön işleme pipeline'ı."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

try:
    from nltk.corpus import stopwords
    _NLTK_OK = True
except ImportError:
    _NLTK_OK = False


# Türkçe için temel stopword kümesi (NLTK'de tam liste olmayabilir, manuel genişletiyoruz)
_DEFAULT_TR_STOPWORDS = {
    "acaba", "altmış", "altı", "ama", "ancak", "arada", "aslında", "ayrıca", "bana",
    "bazı", "belki", "ben", "benden", "beni", "benim", "beri", "beş", "bile", "bin",
    "bir", "birçok", "biri", "birkaç", "birkez", "birşey", "birşeyi", "biz", "bize",
    "bizden", "bizi", "bizim", "böyle", "böylece", "bu", "buna", "bunda", "bundan",
    "bunlar", "bunları", "bunların", "bunu", "bunun", "burada", "çok", "çünkü", "da",
    "daha", "dahi", "de", "defa", "değil", "diye", "doksan", "dokuz", "dolayı",
    "dolayısıyla", "dört", "edecek", "eden", "ederek", "edilecek", "ediliyor",
    "edilmesi", "ediyor", "eğer", "elli", "en", "etmesi", "etti", "ettiği",
    "ettiğini", "gibi", "göre", "halen", "hangi", "hatta", "hem", "henüz", "hep",
    "hepsi", "her", "herhangi", "herkesin", "hiç", "hiçbir", "için", "iki", "ile",
    "ilgili", "ise", "işte", "itibaren", "itibariyle", "kadar", "karşın", "katrilyon",
    "kendi", "kendilerine", "kendini", "kendisi", "kendisine", "kendisini", "kez", "ki",
    "kim", "kimden", "kime", "kimi", "kimse", "kırk", "milyar", "milyon", "mu", "mü",
    "mı", "nasıl", "ne", "neden", "nedenle", "nerde", "nerede", "nereye", "niye",
    "niçin", "o", "olan", "olarak", "oldu", "olduğu", "olduğunu", "olduklarını",
    "olmadı", "olmadığı", "olmak", "olması", "olmayan", "olmaz", "olsa", "olsun",
    "olup", "olur", "olursa", "oluyor", "on", "ona", "ondan", "onlar", "onlardan",
    "onları", "onların", "onu", "onun", "otuz", "oysa", "öyle", "pek", "rağmen",
    "sadece", "sanki", "sekiz", "seksen", "sen", "senden", "seni", "senin", "siz",
    "sizden", "sizi", "sizin", "şey", "şeyden", "şeyi", "şeyler", "şöyle", "şu",
    "şuna", "şunda", "şundan", "şunları", "şunu", "tarafından", "trilyon", "tüm",
    "üç", "üzere", "var", "vardı", "ve", "veya", "ya", "yani", "yapacak", "yapılan",
    "yapılması", "yapıyor", "yapmak", "yaptı", "yaptığı", "yaptığını", "yaptıkları",
    "yedi", "yerine", "yetmiş", "yine", "yirmi", "yoksa", "yüz", "zaten",
}


@lru_cache(maxsize=1)
def turkish_stopwords() -> frozenset:
    words = set(_DEFAULT_TR_STOPWORDS)
    if _NLTK_OK:
        try:
            words.update(stopwords.words("turkish"))
        except LookupError:
            pass
    return frozenset(words)


def tr_lower(text: str) -> str:
    """Türkçe-güvenli küçük harfe çevir."""
    if not isinstance(text, str):
        return ""
    return text.replace("İ", "i").replace("I", "ı").lower()


_PUNCT_RE = re.compile(r"[^\w\sçğıöşüÇĞİÖŞÜ\-]", flags=re.UNICODE)
_NUM_RE = re.compile(r"\d+")
_WS_RE = re.compile(r"\s+")


def clean_text(
    text: str,
    lowercase: bool = True,
    remove_numbers: bool = True,
    remove_stopwords: bool = True,
    min_len: int = 2,
) -> str:
    """Türkçe metin temizleme pipeline'ı."""
    if not isinstance(text, str):
        return ""
    if lowercase:
        text = tr_lower(text)
    # Unicode normalize (bileşik karakterleri standardize et)
    text = unicodedata.normalize("NFC", text)
    # Noktalama temizle (- koruyoruz, kelime içi tire için)
    text = _PUNCT_RE.sub(" ", text)
    # Rakam normalleştir
    if remove_numbers:
        text = _NUM_RE.sub(" sayi ", text)
    # Tokenize et (basit split)
    tokens = _WS_RE.split(text.strip())
    # Stopword + kısa token elemesi
    stops = turkish_stopwords() if remove_stopwords else frozenset()
    tokens = [t for t in tokens if t and t not in stops and len(t) >= min_len]
    return " ".join(tokens)


def batch_clean(texts) -> list[str]:
    """Liste/Series üzerinde clean_text uygula."""
    return [clean_text(t) for t in texts]


if __name__ == "__main__":
    samples = [
        "29 yaşında bir kadın hasta; ilk nöbetini bir ay önce geçirmiş.",
        "BT'de hiçbir şey yok. Tümör değilse olası tanılarımız neler?",
        "Mutasyona uğramış virüsü doğruladık; SSPE tedavisi için Ommaya rezervuarı üzerinden intraventriküler interferon vereceğiz.",
    ]
    for s in samples:
        print(f"Orig: {s}")
        print(f"Clean: {clean_text(s)}")
        print()
