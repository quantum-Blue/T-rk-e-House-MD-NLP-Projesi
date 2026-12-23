"""Gradio web uygulaması: multi-tab UI ile tüm modelleri sunar."""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import BERT_DIR, CLASSICAL_DIR, FIGURES_DIR, TASKS
from src.chatbot.house_bot import HouseBot
from src.data_loader import load_processed
from src.models.ner import RuleBasedNER
from src.preprocessing import clean_text


# ---------- Model yükleme (lazy) ----------

_loaded = {"classical": {}, "bert": {}, "ner": None, "bot": None}


def load_classical(task: str):
    if task not in _loaded["classical"]:
        path = CLASSICAL_DIR / f"{task}.joblib"
        if not path.exists():
            return None
        _loaded["classical"][task] = joblib.load(path)
    return _loaded["classical"][task]


def load_bert(task: str):
    if task not in _loaded["bert"]:
        final_dir = BERT_DIR / task / "final"
        if not final_dir.exists():
            _loaded["bert"][task] = None
            return None
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
            tok = AutoTokenizer.from_pretrained(str(final_dir))
            mdl = AutoModelForSequenceClassification.from_pretrained(str(final_dir))
            pipe = pipeline("text-classification", model=mdl, tokenizer=tok,
                            device=-1, top_k=1, truncation=True, max_length=128)
            _loaded["bert"][task] = pipe
        except Exception as e:
            print(f"BERT yüklenemedi ({task}): {e}")
            _loaded["bert"][task] = None
    return _loaded["bert"][task]


def load_ner() -> RuleBasedNER | None:
    if _loaded["ner"] is None:
        path = CLASSICAL_DIR / "ner_rules.joblib"
        if path.exists():
            _loaded["ner"] = RuleBasedNER.load(path)
    return _loaded["ner"]


def load_bot() -> HouseBot:
    if _loaded["bot"] is None:
        _loaded["bot"] = HouseBot()
    return _loaded["bot"]


# ---------- Inference fonksiyonları ----------

def analyze_text(text: str):
    """Kullanıcı metnini tüm modellerle analiz et."""
    if not text or not text.strip():
        return "Lütfen bir cümle girin.", {}, {}, "—"

    text = text.strip()
    results = {"Klasik ML": {}, "BERT": {}}

    for task in ["intent", "emotion", "sarcasm", "diagnosis_stage", "speaker"]:
        # Klasik model
        pipe = load_classical(task)
        if pipe is not None:
            cleaned = clean_text(text)
            try:
                pred = pipe.predict([cleaned])[0]
                results["Klasik ML"][task] = str(pred)
            except Exception as e:
                results["Klasik ML"][task] = f"err:{e}"
        else:
            results["Klasik ML"][task] = "-"

        # BERT model
        bert = load_bert(task)
        if bert is not None:
            try:
                out = bert(text)
                label = out[0][0]["label"] if isinstance(out[0], list) else out[0]["label"]
                score = out[0][0]["score"] if isinstance(out[0], list) else out[0]["score"]
                results["BERT"][task] = f"{label} ({score:.2f})"
            except Exception as e:
                results["BERT"][task] = f"err:{e}"
        else:
            results["BERT"][task] = "—"

    # NER
    ner_model = load_ner()
    entities = ner_model.extract(text) if ner_model else []
    ent_text = ", ".join(f"{e['text']} [{e['type']}]" for e in entities) if entities else "—"

    # Özet metin
    summary = (
        "## Tahminler\n\n"
        "| Görev | Klasik ML | BERT |\n"
        "|---|---|---|\n"
    )
    for task, info in TASKS.items():
        summary += (
            f"| **{info['description']}** | "
            f"{results['Klasik ML'].get(task, '-')} | "
            f"{results['BERT'].get(task, '—')} |\n"
        )
    summary += f"\n## Tespit Edilen Tıbbi Varlıklar\n{ent_text}\n"

    return summary, results["Klasik ML"], results["BERT"], ent_text


def chat_with_house(message: str, history: list, sarcasm_hint: int = 1):
    """House bot ile konuşma."""
    if not message or not message.strip():
        return history, ""
    bot = load_bot()

    # Kullanıcının niyetini/alaycılığını hızlıca tahmin et
    sarcasm_pipe = load_classical("sarcasm")
    user_sarc = 0
    if sarcasm_pipe is not None:
        try:
            user_sarc = int(sarcasm_pipe.predict([clean_text(message)])[0])
        except Exception:
            user_sarc = 0

    out = bot.respond(message, sarcasm_hint=max(sarcasm_hint, user_sarc))
    reply = out["reply"]
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": reply}]
    return history, ""


def dataset_explorer():
    """Dataset istatistikleri."""
    try:
        with open(FIGURES_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
            summary = json.load(f)
    except FileNotFoundError:
        summary = {"note": "EDA henüz üretilmedi."}

    md = "## Veri Seti Özeti\n\n"
    md += f"- **Toplam satır:** {summary.get('total_rows', '-')}\n"
    md += f"- **Sezon:** {summary.get('seasons', '-')}\n"
    md += f"- **Bölüm:** {summary.get('episodes', '-')}\n"
    md += f"- **Normalize edilmiş konuşmacı sayısı:** {summary.get('speakers_after_normalize', '-')}\n"
    md += f"- **Ortalama metin uzunluğu:** {summary.get('avg_text_length', 0):.1f} karakter\n"
    md += f"- **Alaycılık oranı:** %{summary.get('sarcasm_positive_rate', 0) * 100:.1f}\n"
    md += f"- **Toplam tıbbi varlık:** {summary.get('entity_count', '-')}\n"

    figs = [
        FIGURES_DIR / "eda_speaker_counts.png",
        FIGURES_DIR / "eda_label_distributions.png",
        FIGURES_DIR / "eda_season_distribution.png",
        FIGURES_DIR / "eda_wordcloud_house.png",
    ]
    figs = [str(p) for p in figs if p.exists()]
    return md, figs


def model_comparison():
    """Klasik ML vs BERT karşılaştırma tablosu."""
    md = "## Klasik ML vs BERT\n\n"
    cls_path = FIGURES_DIR / "classical_summary.csv"
    bert_path = FIGURES_DIR / "bert_summary.csv"

    if cls_path.exists():
        md += "### Klasik ML (en iyi model per görev)\n\n"
        md += pd.read_csv(cls_path).to_markdown(index=False, floatfmt=".3f") + "\n\n"
    if bert_path.exists():
        md += "### BERT Fine-tuned\n\n"
        md += pd.read_csv(bert_path).to_markdown(index=False, floatfmt=".3f") + "\n\n"

    imgs = sorted(p for p in FIGURES_DIR.glob("cm_*.png"))
    return md, [str(p) for p in imgs]


# ---------- Gradio UI ----------

EXAMPLES = [
    "29 yaşında bir kadın hasta; ilk nöbetini bir ay önce geçirmiş.",
    "BT'de hiçbir şey yok. Tümör değilse olası tanılarımız neler?",
    "Mutasyona uğramış virüsü doğruladık; SSPE tedavisi için Ommaya rezervuarı üzerinden intraventriküler interferon vereceğiz.",
    "Harika, bir hasta daha öldü. Günaydın.",
    "Lupus olabilir mi?",
]


def build_app() -> gr.Blocks:
    with gr.Blocks(title="BIM 432 NLP — House MD", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🩺 BIM 432 — Türkçe House MD NLP Projesi\n"
                    "**Grup:** Burak CAN, Muhammed Enes BAL\n\n"
                    "Türkçe tıbbi diyaloglar üzerinde niyet, duygu, alaycılık, teşhis aşaması, "
                    "konuşmacı sınıflandırma + tıbbi varlık tanıma + Dr. House sohbet botu.")

        with gr.Tab("🔍 Metin Analizi"):
            gr.Markdown("Bir Türkçe cümle girin — tüm sınıflandırıcılar ve NER birlikte çalışır.")
            with gr.Row():
                inp = gr.Textbox(label="Metin", lines=3, placeholder="Örn: 29 yaşında hasta, nöbet geçiriyor...")
            with gr.Row():
                btn = gr.Button("Analiz Et", variant="primary")
            with gr.Row():
                out_md = gr.Markdown()
            with gr.Row():
                out_cls = gr.JSON(label="Klasik ML Tahminleri")
                out_bert = gr.JSON(label="BERT Tahminleri")
            out_ner = gr.Textbox(label="Tıbbi Varlıklar")
            gr.Examples(EXAMPLES, inputs=inp)
            btn.click(analyze_text, inputs=inp, outputs=[out_md, out_cls, out_bert, out_ner])

        with gr.Tab("💬 Dr. House Bot"):
            gr.Markdown("Dr. House tarzında (retrieval tabanlı) sohbet bot. Gerçek House replikleri ile yanıt verir.")
            chat = gr.Chatbot(type="messages", height=400,
                              label="Dr. House", show_copy_button=True)
            with gr.Row():
                msg = gr.Textbox(placeholder="Hastanızın semptomlarını yazın...", label="Mesajınız", scale=4)
                sarc = gr.Slider(0, 1, value=1, step=1, label="Alaycılık seviyesi", scale=1)
            send = gr.Button("Gönder", variant="primary")
            send.click(chat_with_house, inputs=[msg, chat, sarc], outputs=[chat, msg])
            msg.submit(chat_with_house, inputs=[msg, chat, sarc], outputs=[chat, msg])

        with gr.Tab("📊 Veri Keşfi"):
            md_out = gr.Markdown()
            gal = gr.Gallery(label="Görseller", columns=2, height=500)
            demo.load(dataset_explorer, outputs=[md_out, gal])

        with gr.Tab("📈 Model Karşılaştırma"):
            cmp_md = gr.Markdown()
            cmp_gal = gr.Gallery(label="Confusion Matrix'ler", columns=2, height=500)
            demo.load(model_comparison, outputs=[cmp_md, cmp_gal])

        with gr.Tab("ℹ️ Hakkında"):
            gr.Markdown("""
            ## Proje Bilgisi

            - **Ders:** BIM 432 — Doğal Dil İşleme
            - **Grup:** Burak CAN, Muhammed Enes BAL
            - **Veri seti:** Last_HouseMD_DataSet.xlsx (7.281 Türkçe diyalog, 8 sezon)
            - **Modeller:**
                - Klasik ML: TF-IDF (word+char) + Logistic Regression / Linear SVM / Random Forest
                - Transformer: `dbmdz/bert-base-turkish-cased` fine-tuned
                - NER: Sözlük tabanlı (training set'ten çıkarılan 3000+ tıbbi terim)
            - **Görevler:** Niyet (9), Duygu (9), Alaycılık (binary), Teşhis Aşaması (8), Konuşmacı (11), Tıbbi NER

            ## ⚠️ Etik Uyarı

            Bu sistem **sadece akademik araştırma ve demonstrasyon** amaçlıdır.
            - Dr. House Bot **gerçek tıbbi tavsiye vermez**. Kurgusal bir TV karakteri taklididir.
            - Tahminler tıbbi karar vermek için **asla** kullanılmamalıdır.
            - Türkçe veri setinin boyutu sınırlıdır; modeller üretim kalitesinde değildir.
            - Gerçek tıbbi sorunlar için lisanslı bir hekime başvurun.
            """)
    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)
