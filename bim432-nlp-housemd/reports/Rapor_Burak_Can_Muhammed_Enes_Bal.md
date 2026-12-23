# BIM 432 — Doğal Dil İşleme Projesi
## Türkçe House MD Veri Seti ile Çok Görevli NLP Pipeline'ı

**Ders:** BIM 432 — Doğal Dil İşleme
**Üniversite:** İstanbul Sabahattin Zaim Üniversitesi, Bilgisayar Mühendisliği
**Grup Üyeleri:** Burak CAN · Muhammed Enes BAL
**Teslim Tarihi:** 17 Mayıs 2026

---

## Özet (Abstract)

Bu çalışmada, Türkçe altyazı temelli **House MD** diyalog veri seti (7.281 cümle, 8 sezon, 146 bölüm) kullanılarak çok görevli bir doğal dil işleme (NLP) pipeline'ı tasarlanmıştır. Pipeline, **niyet sınıflandırma, duygu sınıflandırma, alaycılık tespiti, teşhis aşaması sınıflandırma, konuşmacı kimlik tespiti** ve **tıbbi varlık tanıma (NER)** olmak üzere altı görev içerir. Her görev için hem klasik makine öğrenmesi (TF-IDF + Logistic Regression / Linear SVM / Random Forest) hem de Türkçe BERT (`dbmdz/bert-base-turkish-cased`) fine-tuning yaklaşımları karşılaştırılmıştır. Ek olarak TF-IDF tabanlı **retrieval chatbot** (Dr. House) ve **Gradio** üzerinde multi-tab canlı demo geliştirilmiştir. Tıbbi NER için sözlük tabanlı baseline eğitim setinden çıkarılan 3.000+ terim üzerinde kurulmuştur. Çalışma, veri kalitesi, etiket temizliği ve etik sınırlamalar üzerine de detaylı tartışma içerir.

## 1. Giriş ve Motivasyon

Türkçe, NLP alanında kaynak sıkıntısı çeken dillerden biridir; özellikle **tıbbi metinler** üzerinde yapılandırılmış veri setleri oldukça kısıtlıdır. House MD veri seti, Türkçeye çevrilmiş tıbbi diyalogları içerdiği için hem **tıbbi NER**, hem de **karakterizasyon (konuşmacı tespiti, alaycılık tespiti)** gibi görevler için verimli bir test ortamı sunar. Bu projede hedeflerimiz:

1. **Çok görevli** bir NLP pipeline'ı tasarlamak (5 sınıflandırma + 1 NER).
2. Klasik ML ve Transformer tabanlı yaklaşımları **karşılaştırmalı** olarak değerlendirmek.
3. Tıbbi diyalogları karakterize edebilen retrieval tabanlı bir **chatbot** geliştirmek.
4. Tüm pipeline'ı **Gradio** arayüzüyle canlı demo olarak sunmak.
5. Tıbbi NLP uygulamalarının **etik sınırlarını** tartışmak.

## 2. Veri Seti

### 2.1 Kaynak ve Yapı

| Özellik | Değer |
|---|---|
| Dosya | `Last_HouseMD_DataSet.xlsx` |
| Satır sayısı | **7.281** |
| Sezon sayısı | 8 |
| Bölüm sayısı | 146 |
| Ortalama metin uzunluğu | 66 karakter |
| Alaycılık pozitif oranı | %5.6 |
| Toplam tıbbi varlık (entity) | 13.239 |

**Sütunlar:** `season, episode, speaker, Symptom, Test, Drug, Procedure, Intent, diagnosis_stage, Sarcasm, Emotion, Organ, correct_prediction, model_prediction, text, medical_entities`.

### 2.2 Veri Kalitesi Sorunları

Ham veri seti incelendiğinde tespit edilen başlıca kirlilikler:

1. **Etiket varyansı** — `Intent` sütununda 218 farklı değer, `Emotion` sütununda 249 farklı değer ("Açıklama" vs "açıklama", "notr" vs "nötr", vb.).
2. **Binary kirlilikleri** — `Sarcasm` kolonunda sayısal olmayan 8 ayrı değer (`0`, `1`, `hayır`, `alaycı`, vb.).
3. **Karakter varyansı** — `speaker` kolonunda 241 farklı değer ("House", "Dr. House", "Dr.House", "Gregory House", vb.).
4. **Boş değerler** — `Symptom` %36, `Test` %63, `Drug` %69, `Procedure` %69, `model_prediction` %80 boş.
5. **JSON parse hataları** — `medical_entities` kolonunda bazı satırlarda tek-tırnak formatı var (standart JSON değil).

### 2.3 Normalizasyon Stratejisi

Her etiket kolonu için **top-N + "diğer" ** stratejisi uygulandı:

| Görev | Sınıf Sayısı | Sınıflar |
|---|---|---|
| Niyet | 9 | açıklama, hipotez, soru, talimat, tanı, tedavi, değerlendirme, şaka, diğer |
| Duygu | 9 | nötr, ciddi, alaycı, endişeli, analitik, kararlı, panik, şaşkın, diğer |
| Alaycılık | 2 | 0 (değil), 1 (alaycı) |
| Teşhis aşaması | 8 | değerlendirme, hipotez, test, tedavi, yok, kesin_tanı, ayırıcı_tanı, diğer |
| Konuşmacı | 11 | House, Foreman, Chase, Cameron, Taub, Thirteen, Wilson, Cuddy, Kutner, Masters, Diğer |

**Speaker normalizasyonu:** Türkçe-güvenli lowercase + "dr." prefix'i temizleme + isim-soyisim birleştirme.

### 2.4 Veri Bölütleme

**Episode-bazlı stratified split** uygulandı (aynı bölümün cümleleri farklı split'lere düşmesin — aksi halde data leakage olurdu):

- Train: **5.905** satır (%81)
- Validation: **679** satır (%9)
- Test: **697** satır (%10)

## 3. Ön İşleme Metodolojisi

`src/preprocessing.py` içinde Türkçe-duyarlı temizleme pipeline'ı:

1. **Türkçe-güvenli lowercase** — `İ → i`, `I → ı` dönüşümleri
2. **Unicode normalize** — NFC formuna standardize
3. **Noktalama temizliği** — kelime içi tireler (örn. `lomber-ponksiyon`) korunur
4. **Rakam normalleştirme** — `\d+ → sayi` (sayıların model için anlamını azaltmak için)
5. **Stopword eleme** — 148 Türkçe stopword (NLTK + elle genişletilmiş liste)
6. **Minimum token uzunluğu** — 2 karakterden kısa tokenlar kaldırılır

**Özellik çıkarımı** (`src/feature_extraction.py`):
- **Word TF-IDF:** 1-2 gram, `max_features=20000`, `min_df=2`, `sublinear_tf=True`
- **Char TF-IDF:** 3-5 gram `char_wb`, `max_features=15000` — Türkçe eklemli morfoloji için önemli
- İki vektörleştirici `FeatureUnion` ile birleştirildi (35.000 özellik).

## 4. Modelleme

### 4.1 Klasik Makine Öğrenmesi

Her görev için üç model karşılaştırıldı: **Logistic Regression, LinearSVC, RandomForest**. `class_weight="balanced"` ile dengesiz sınıf dağılımları dengelendi. Hiperparametreler varsayılan `C=1.0`, 200 ağaç. En iyi model (val set macro-F1) pickle olarak kaydedildi.

**Sonuçlar (test set):**

| Görev | En İyi Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|---|
| Niyet | LogReg | 0.386 | 0.264 | 0.400 |
| Duygu | LinearSVC | 0.405 | 0.199 | 0.420 |
| Alaycılık | LogReg | 0.912 | 0.570 | 0.913 |
| Teşhis aşaması | LogReg | 0.288 | 0.263 | 0.278 |
| Konuşmacı | LogReg | 0.235 | 0.157 | 0.260 |

> Not: Alaycılık için yüksek accuracy (%91) dengesiz dağılım (%5.6 pozitif) sebebiyle kısmen yanıltıcıdır; macro-F1 (0.57) gerçek performansı yansıtır.

### 4.2 Türkçe BERT Fine-Tuning

**Model:** `dbmdz/bert-base-turkish-cased` (110M parametre, Hugging Face).

**Eğitim yapılandırması:**
- Max length: 128 token
- Batch size: 16 (train), 32 (eval)
- Epochs: 3 (early stopping patience=2)
- Learning rate: 2e-5, warmup 100 step
- Weight decay: 0.01
- FP16 mixed precision (GPU hızı için)
- Donanım: NVIDIA RTX 4070 Ti Super (16 GB VRAM)

Her görev için `macro_f1`'a göre val set üzerinde en iyi checkpoint `load_best_model_at_end=True` ile seçildi.

**Sonuçlar (test set):**

| Görev | Accuracy | Macro F1 | Weighted F1 | Eğitim Süresi |
|---|---|---|---|---|
| Niyet | 0.604 | 0.317 | 0.548 | 58 sn |
| Duygu | 0.601 | 0.197 | 0.528 | 56 sn |
| Alaycılık | 0.953 | 0.637 | 0.940 | 59 sn |
| Teşhis aşaması | 0.382 | 0.332 | 0.342 | 56 sn |
| Konuşmacı | 0.395 | 0.129 | 0.316 | 56 sn |

### 4.3 Sonuç Karşılaştırması (Klasik ML vs BERT)

| Görev | Klasik Acc | **BERT Acc** | Δ Acc | Klasik F1 | **BERT F1** | Δ F1 |
|---|---|---|---|---|---|---|
| Niyet | 0.386 | **0.604** | **+0.218** | 0.264 | **0.317** | +0.053 |
| Duygu | 0.405 | **0.601** | **+0.196** | 0.199 | 0.197 | ≈ 0 |
| Alaycılık | 0.912 | **0.953** | +0.041 | 0.570 | **0.637** | +0.067 |
| Teşhis aşaması | 0.288 | **0.382** | +0.094 | 0.263 | **0.332** | +0.069 |
| Konuşmacı | 0.235 | **0.395** | **+0.160** | 0.157 | 0.129 | -0.028 |

**Analiz:**
- BERT, **accuracy**'de beş görevin tümünde klasik ML'i geride bıraktı; özellikle **Niyet (+22 puan)**, **Duygu (+20 puan)** ve **Konuşmacı (+16 puan)** görevlerinde belirgin kazanç var.
- **Macro F1** değerleri daha dengesiz — Duygu ve Konuşmacı görevlerinde BERT macro F1'i klasik ML'e benzer/düşük. Bu, **ağır çoğunluk sınıfı tahmini** yapmasından kaynaklanıyor (veri dengesiz: Emotion'da "nötr" %43, Speaker'da "House" %35).
- **Alaycılık** görevi yüksek accuracy (%95)'ye rağmen macro F1=0.64 ile sınıf dengesizliğinin (pozitif oran %5.6) etkisini gösteriyor.
- Genel olarak BERT, **zengin morfolojik bağlam** gerektiren görevlerde üstünlüğünü net olarak ortaya koydu.

Karşılaştırma grafikleri: `reports/figures/compare_accuracy.png`, `compare_macro_f1.png`, `compare_weighted_f1.png`.

## 5. Tıbbi Varlık Tanıma (NER)

### 5.1 Sözlük Tabanlı Baseline

`medical_entities` JSON kolonundan train set için sözlük çıkarıldı:

| Tür | Terim Sayısı |
|---|---|
| Symptom | 1.174 |
| Test | 600 |
| Drug | 463 |
| Procedure | 382 |
| Disease | 1.234 |
| Organ | 231 |

Regex tabanlı kelime sınırlı eşleştirme ile test set üzerinde değerlendirildi:

| Metrik | Değer |
|---|---|
| Precision | 0.236 |
| Recall | 0.209 |
| F1 | 0.221 |

Düşük performansın nedenleri: (1) Test set'teki yeni terimler sözlükte yok, (2) kısmi eşleşmeler (ör. "nöbet" vs "karışık kısmi nöbet") kaçırılıyor. İleri çalışma olarak BERT token-classification önerilmektedir.

## 6. Dr. House Chatbot

**Mimari:** Retrieval tabanlı — kullanıcı mesajı TF-IDF ile vektörleştirilir, train set'indeki House repliklerine (2.045 satır) cosine similarity ile eşleştirilir. Top-k eşleşmeler arasından alaycılık puanına göre tercih yapılır. Replik, rastgele bir House-tarzı giriş cümlesiyle sunulur.

**Örnek:**

> **Kullanıcı:** "Hastamın başı ağrıyor ve nöbet geçiriyor."
> **House Bot:** "Herkes yalan söyler. Özellikle hastalar.
> > Ayağım birden uyuştu. Pantolonu ıslak. İdrar kaçırma. Karışık kısmi nöbet geçiriyor.
> > (Referans: S6E21)"

## 7. Canlıya Alma (Deployment)

**Gradio** multi-tab web uygulaması (`src/app.py`):

1. **Metin Analizi** — kullanıcı cümlesini tüm sınıflandırıcılar + NER ile analiz eder, yan yana Klasik ML ve BERT tahminlerini gösterir.
2. **Dr. House Bot** — sohbet arayüzü.
3. **Veri Keşfi** — istatistikler + EDA grafikleri.
4. **Model Karşılaştırma** — confusion matrix'ler + metrik tabloları.
5. **Hakkında / Etik** — feragatname.

Başlatma: `python scripts/launch_app.py` → `http://localhost:7860`.

## 8. Etik Değerlendirme

### 8.1 Temel Kısıtlamalar

- **Kurgusal veri kaynağı:** House MD bir tıp dizisidir. Diziyi yazan senaristlerin amacı dramaturjidir, tıbbi doğruluk değil. Bu nedenle modelin "teşhis aşaması" tahmini **asla** gerçek tıbbi karar vermek için kullanılmamalıdır.
- **Dağılım sapması:** 146 bölümden oluşan sınırlı bir veri seti, gerçek hasta-hekim diyaloğu dağılımını temsil etmez.
- **Dil sınırlaması:** Yalnızca Türkçe çeviri üzerinden eğitildi; orijinal İngilizce veya diğer dillere genelleme yetersizdir.

### 8.2 Kimlik Taklidi ve Karakter Etiği

Dr. House Bot, gerçek bir Türk hekimi ya da gerçek bir uzman taklit etmez — **kurgusal bir karakterin** retrieval tabanlı tekrarıdır. Buna rağmen:
- Kullanıcılar kasıtlı veya kasıtsız olarak bot'un yanıtlarını **otoriter bir tıbbi görüş** olarak yorumlayabilir.
- Bu risk, arayüzde açık bir **feragatname** ile azaltılmıştır.

### 8.3 Alaycılık Tespiti Riskleri

Alaycılık (sarcasm) tespiti modelimiz, eğitildiği diyaloğun dar kapsamı nedeniyle **genel sosyal medya veya iş ortamlarında yanlış sonuç verir**. Model, House karakterinin alaycılık kalıplarını öğrenmiştir; farklı alan verilerine genelleme sınırlıdır.

### 8.4 Veri Önyargısı

- **Karakter dengesizliği:** House'un 2.045 satırı, Masters'ın 94 satırına karşılık. Konuşmacı sınıflandırmada minör karakterler zayıf temsil edilir.
- **Sezon eğilimi:** İlk sezonlar teşhis ağırlıklı, son sezonlar karakter gelişimi ağırlıklı — modele sezon-bazlı bir önyargı işlemiş olabilir.

### 8.5 Şeffaflık ve Açık Kaynak

Tüm kod, modeller (eğitim script'leriyle) ve rapor GitHub üzerinde açık kaynak olarak yayınlanmıştır. Kullanılan pretrained model (`dbmdz/bert-base-turkish-cased`) MIT lisansıyla açık kaynaktır.

### 8.6 Uyarı (Disclaimer)

Bu sistem **yalnızca akademik araştırma ve eğitim amaçlıdır**. Hiçbir tıbbi karar, teşhis veya tedavi önerisi bu sistem çıktısından türetilmemelidir. Gerçek sağlık sorunları için lisanslı bir sağlık profesyoneline başvurun.

## 9. Sonuç ve Gelecek Çalışmalar

Bu proje, Türkçe tıbbi diyalog verisinde uçtan uca bir NLP pipeline'ının uygulanabilirliğini göstermiştir. **Temel bulgular:**

1. Türkçe BERT, kısıtlı veri boyutuna rağmen klasik ML'e kıyasla kayda değer iyileştirme sağladı.
2. Sözlük tabanlı NER baseline'ı, düşük F1 (0.22) ile sınırlı kaldı — token-classification fine-tuning gerekiyor.
3. Retrieval tabanlı chatbot, karakter-uyumlu yanıtlar üretmekte başarılı; ancak generatif bir yaklaşım (LLM fine-tuning) daha esnek sonuç verebilir.
4. Etik açıdan, tıbbi NLP uygulamalarının **sürümsel sınırlamaları** açık ve şeffaf şekilde belirtilmelidir.

**Gelecek çalışmalar:**
- Token-classification tabanlı BERT NER
- Veri setini zenginleştirme (ilave diyalog transkriptleri, veri arttırma)
- LLM tabanlı generatif chatbot (ör. Turkish-Llama ile LoRA fine-tuning)
- Multi-task joint learning (tek BERT başı → 5 görev birden)

## 10. Kaynakça

1. **Hugging Face Transformers** — Wolf, T. et al. (2020). *Transformers: State-of-the-Art Natural Language Processing*. EMNLP 2020 Demos.
2. **Turkish BERT** — Schweter, S. (2020). *BERTurk — BERT models for Turkish*. https://github.com/stefan-it/turkish-bert
3. **scikit-learn** — Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830.
4. **Gradio** — Abid, A. et al. (2019). *Gradio: Hassle-Free Sharing and Testing of ML Models in the Wild*. arXiv:1906.02569.
5. **NLTK** — Bird, S., Klein, E., Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly.
6. **House MD** — Fox Broadcasting Company (2004-2012). Orijinal diyaloglar.

---

## Ek A — Proje Deposu

- GitHub: (kullanıcı tarafından doldurulacak)
- Gradio demo: `python scripts/launch_app.py` → `http://localhost:7860`

## Ek B — Yeniden Üretim (Reproducibility)

```bash
# 1. Bağımlılıklar
pip install -r requirements.txt
# (CUDA için ayrıca)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 2. NLTK verisi
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

# 3. Tüm modelleri eğit
python scripts/run_training.py

# 4. Gradio uygulamasını başlat
python scripts/launch_app.py
```
