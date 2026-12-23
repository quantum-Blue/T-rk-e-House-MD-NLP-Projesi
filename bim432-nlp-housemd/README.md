# BIM 432 — Türkçe House MD NLP Projesi

**Ders:** BIM 432 — Doğal Dil İşleme
**Grup:** Burak CAN · Muhammed Enes BAL
**Veri seti:** `Last_HouseMD_DataSet.xlsx` (7.281 Türkçe diyalog · 8 sezon · 146 bölüm)

Türkçe tıbbi diyaloglar üzerinde **çok görevli sınıflandırma** (niyet, duygu, alaycılık, teşhis aşaması, konuşmacı), **tıbbi varlık tanıma (NER)** ve **Dr. House tarzı retrieval chatbot** geliştirdiğimiz bir NLP projesi. Klasik ML (TF-IDF + LogReg/SVM/RF) ve Türkçe BERT (`dbmdz/bert-base-turkish-cased`) yaklaşımları karşılaştırmalı olarak sunulmaktadır. Tüm pipeline **Gradio** üzerinde canlı demo olarak servisleştirilmiştir.

## Sonuç Özeti

| Görev | Klasik ML Acc | **BERT Acc** | Klasik F1 | **BERT F1** |
|---|---|---|---|---|
| Niyet | 0.386 | **0.604** | 0.264 | **0.317** |
| Duygu | 0.405 | **0.601** | 0.199 | 0.197 |
| Alaycılık | 0.912 | **0.953** | 0.570 | **0.637** |
| Teşhis Aşaması | 0.288 | **0.382** | 0.263 | **0.332** |
| Konuşmacı | 0.235 | **0.395** | 0.157 | 0.129 |

**NER (sözlük tabanlı):** P=0.24 · R=0.21 · F1=0.22 (baseline)

## Hızlı Başlangıç

### Ortam Kurulumu

```bash
# Sanal ortam
python -m venv venv
source venv/bin/activate   # Windows PowerShell: .\venv\Scripts\Activate.ps1

# Bağımlılıklar
pip install -r requirements.txt

# CUDA destekli PyTorch (GPU varsa — önerilir)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# NLTK verisi
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
```

### Eğitim ve Demo

```bash
# 1) Veri seti hazırlığı + klasik ML + NER + chatbot
python scripts/run_training.py --skip-bert

# 2) BERT fine-tuning (5 görev, GPU'da ~5 dakika)
python -m src.models.bert_trainer

# 3) EDA grafikleri + karşılaştırma tabloları
python scripts/generate_eda.py
python scripts/generate_comparison.py

# 4) Gradio canlı demo (http://localhost:7860)
python scripts/launch_app.py

# 5) Sunum dosyasını üret (isteğe bağlı, zaten repo'da var)
python scripts/generate_pptx.py
```

## Proje Yapısı

```
Proje/
├── data/
│   ├── raw/Last_HouseMD_DataSet.xlsx        # Ham veri seti
│   └── processed/                           # Normalize edilmiş train/val/test
├── src/
│   ├── config.py                            # Etiket listeleri, model ayarları
│   ├── data_loader.py                       # Excel yükleme + normalizasyon + split
│   ├── preprocessing.py                     # Türkçe metin temizleme
│   ├── feature_extraction.py                # TF-IDF (word + char) FeatureUnion
│   ├── evaluation.py                        # Metrikler + confusion matrix
│   ├── app.py                               # Gradio multi-tab UI
│   ├── models/
│   │   ├── classical.py                     # LogReg / SVM / RF çok görevli eğitim
│   │   ├── bert_trainer.py                  # Türkçe BERT fine-tuning
│   │   └── ner.py                           # Sözlük tabanlı tıbbi NER
│   └── chatbot/
│       └── house_bot.py                     # TF-IDF retrieval chatbot
├── scripts/
│   ├── run_training.py                      # Tüm pipeline eğitimi
│   ├── generate_eda.py                      # EDA görselleri
│   ├── generate_comparison.py               # Klasik vs BERT karşılaştırma
│   ├── generate_pptx.py                     # PPTX sunum oluşturucu
│   └── launch_app.py                        # Gradio başlatıcı
├── models/
│   ├── classical/                           # .joblib pickle'lar
│   └── bert/                                # BERT fine-tuned checkpoint'ler
├── reports/
│   ├── figures/                             # EDA ve karşılaştırma grafikleri
│   └── Rapor_Burak_Can_Muhammed_Enes_Bal.md # Yazılı rapor (Türkçe)
├── presentation/
│   └── Sunum_Burak_Can_Muhammed_Enes_Bal.pptx
├── requirements.txt
└── README.md
```

## Görevler ve Etiketler

| Görev | Sınıf Sayısı | Sınıflar |
|---|---|---|
| Niyet | 9 | açıklama, hipotez, soru, talimat, tanı, tedavi, değerlendirme, şaka, diğer |
| Duygu | 9 | nötr, ciddi, alaycı, endişeli, analitik, kararlı, panik, şaşkın, diğer |
| Alaycılık | 2 | 0, 1 |
| Teşhis Aşaması | 8 | değerlendirme, hipotez, test, tedavi, yok, kesin_tanı, ayırıcı_tanı, diğer |
| Konuşmacı | 11 | House, Foreman, Chase, Cameron, Taub, Thirteen, Wilson, Cuddy, Kutner, Masters, Diğer |

## Teknik Notlar

- **Split stratejisi:** Episode-bazlı (aynı bölüm farklı split'lere düşmez → data leakage önlemi).
- **Donanım:** RTX 4070 Ti Super (16 GB VRAM) · Windows 11 · Python 3.10 · CUDA 12.1.
- **Tek BERT görevinin eğitim süresi:** ~1 dakika (3 epoch, batch=16, FP16).

## Etik Uyarı

Bu sistem **yalnızca akademik araştırma ve demonstrasyon** amaçlıdır.
- Dr. House Bot **gerçek tıbbi tavsiye vermez** — kurgusal bir TV karakterinin retrieval tabanlı taklididir.
- Model tahminleri tıbbi karar için **asla** kullanılmamalıdır.
- Gerçek sağlık sorunları için lisanslı bir hekime başvurun.

Detaylı etik değerlendirme için `reports/Rapor_Burak_Can_Muhammed_Enes_Bal.md` dosyasına bakınız.

## Lisans

MIT — `LICENSE` dosyasına bakınız. Pretrained BERT modeli `dbmdz/bert-base-turkish-cased` MIT lisansıyla açık kaynaktır.
