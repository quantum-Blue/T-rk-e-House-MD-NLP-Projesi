"""python-pptx ile sunum dosyası oluşturur."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor

from src.config import FIGURES_DIR, ROOT


TITLE_COLOR = RGBColor(0x1F, 0x3B, 0x72)      # koyu lacivert
ACCENT_COLOR = RGBColor(0xB4, 0x22, 0x22)     # House'un kırmızısı
TEXT_COLOR = RGBColor(0x1F, 0x2A, 0x3E)
LIGHT_BG = RGBColor(0xF5, 0xF5, 0xF7)


def _set_title_style(tf, color=TITLE_COLOR, size=36, bold=True):
    for p in tf.paragraphs:
        for run in p.runs:
            run.font.color.rgb = color
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.name = "Calibri"


def _set_body_style(tf, size=18, color=TEXT_COLOR):
    for p in tf.paragraphs:
        for run in p.runs:
            run.font.size = Pt(size)
            run.font.color.rgb = color
            run.font.name = "Calibri"


def _add_footer(slide, prs):
    left = Inches(0.3)
    top = prs.slide_height - Inches(0.4)
    width = prs.slide_width - Inches(0.6)
    height = Inches(0.3)
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.text = "BIM 432 Doğal Dil İşleme Projesi — Burak CAN · Muhammed Enes BAL"
    for p in tf.paragraphs:
        p.alignment = PP_ALIGN.CENTER
        for run in p.runs:
            run.font.size = Pt(10)
            run.font.color.rgb = RGBColor(0x77, 0x77, 0x77)


def add_title_slide(prs):
    layout = prs.slide_layouts[6]  # boş
    slide = prs.slides.add_slide(layout)

    # Başlık
    tx = slide.shapes.add_textbox(Inches(0.6), Inches(1.2), prs.slide_width - Inches(1.2), Inches(1.3))
    tf = tx.text_frame
    tf.text = "Türkçe House MD NLP Projesi"
    _set_title_style(tf, size=44, bold=True)
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER

    # Alt başlık
    tx = slide.shapes.add_textbox(Inches(0.6), Inches(2.6), prs.slide_width - Inches(1.2), Inches(0.8))
    tf = tx.text_frame
    tf.text = "Çok görevli sınıflandırma, tıbbi NER ve Dr. House chatbot"
    _set_title_style(tf, color=ACCENT_COLOR, size=22, bold=False)
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER

    # Grup bilgisi
    tx = slide.shapes.add_textbox(Inches(0.6), Inches(4.2), prs.slide_width - Inches(1.2), Inches(2))
    tf = tx.text_frame
    p = tf.paragraphs[0]
    p.text = "Burak CAN"
    p.alignment = PP_ALIGN.CENTER
    p.runs[0].font.size = Pt(24)
    p.runs[0].font.color.rgb = TEXT_COLOR

    p2 = tf.add_paragraph()
    p2.text = "Muhammed Enes BAL"
    p2.alignment = PP_ALIGN.CENTER
    p2.runs[0].font.size = Pt(24)
    p2.runs[0].font.color.rgb = TEXT_COLOR

    p3 = tf.add_paragraph()
    p3.text = ""
    p4 = tf.add_paragraph()
    p4.text = "BIM 432 — Doğal Dil İşleme · Mayıs 2026"
    p4.alignment = PP_ALIGN.CENTER
    p4.runs[0].font.size = Pt(16)
    p4.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)


def add_content_slide(prs, title, bullets=None, image_path=None, image_left=None):
    layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(layout)

    # Başlık
    tx = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), prs.slide_width - Inches(1), Inches(0.9))
    tf = tx.text_frame
    tf.text = title
    _set_title_style(tf, size=30)

    # Başlık altına kırmızı çizgi
    from pptx.shapes.connector import Connector
    left_line = slide.shapes.add_connector(1, Inches(0.5), Inches(1.15), Inches(2), Inches(1.15))
    left_line.line.color.rgb = ACCENT_COLOR
    left_line.line.width = Pt(3)

    body_top = Inches(1.35)
    body_height = Inches(5.3)

    if bullets:
        if image_path:
            body_width = Inches(5.2)
        else:
            body_width = prs.slide_width - Inches(1)
        tx = slide.shapes.add_textbox(Inches(0.5), body_top, body_width, body_height)
        tf = tx.text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = "• " + b
            p.space_after = Pt(8)
            for run in p.runs:
                run.font.size = Pt(18)
                run.font.color.rgb = TEXT_COLOR
                run.font.name = "Calibri"

    if image_path and Path(image_path).exists():
        if bullets:
            slide.shapes.add_picture(str(image_path), Inches(5.8), body_top,
                                     width=Inches(4.0))
        else:
            slide.shapes.add_picture(str(image_path), Inches(1.5), body_top,
                                     width=Inches(7.0))

    _add_footer(slide, prs)
    return slide


def add_table_slide(prs, title, headers, rows, notes=None):
    layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(layout)

    tx = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), prs.slide_width - Inches(1), Inches(0.9))
    tf = tx.text_frame
    tf.text = title
    _set_title_style(tf, size=30)

    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_left = Inches(0.5)
    table_top = Inches(1.4)
    table_width = prs.slide_width - Inches(1)
    table_height = Inches(0.4 * n_rows)

    tbl = slide.shapes.add_table(n_rows, n_cols, table_left, table_top, table_width, table_height).table

    # Header
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = TITLE_COLOR
        for p in cell.text_frame.paragraphs:
            for run in p.runs:
                run.font.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                run.font.size = Pt(14)
            p.alignment = PP_ALIGN.CENTER

    # Data rows
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(val)
            if i % 2 == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = LIGHT_BG
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(13)
                    run.font.color.rgb = TEXT_COLOR
                p.alignment = PP_ALIGN.CENTER

    if notes:
        tx = slide.shapes.add_textbox(Inches(0.5), prs.slide_height - Inches(1.2),
                                      prs.slide_width - Inches(1), Inches(0.6))
        tf = tx.text_frame
        tf.word_wrap = True
        tf.text = notes
        for p in tf.paragraphs:
            for run in p.runs:
                run.font.size = Pt(12)
                run.font.italic = True
                run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    _add_footer(slide, prs)
    return slide


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1. Kapak
    add_title_slide(prs)

    # 2. Problem Tanımı
    add_content_slide(
        prs,
        "Problem Tanımı & Motivasyon",
        bullets=[
            "Türkçe tıbbi NLP için yapılandırılmış veri seti kısıtlı",
            "House MD diyaloğu 7.281 cümle · 8 sezon · 146 bölüm — hem tıbbi hem karakteristik",
            "Çok görevli öğrenme: niyet, duygu, alaycılık, teşhis aşaması, konuşmacı, NER",
            "Klasik ML (TF-IDF) vs Türkçe BERT karşılaştırması",
            "Dr. House stilinde retrieval tabanlı chatbot + Gradio canlı demo",
            "Etik: kurgusal karakter, tıbbi sorumluluk ve önyargı tartışması",
        ],
    )

    # 3. Veri Seti
    add_content_slide(
        prs,
        "Veri Seti — Last_HouseMD_DataSet.xlsx",
        bullets=[
            "7.281 Türkçe diyalog satırı (8 sezon, 146 bölüm)",
            "16 sütun: season, episode, speaker, Intent, Emotion, Sarcasm, diagnosis_stage, medical_entities …",
            "Ortalama metin uzunluğu: 66 karakter · Max: 515",
            "Dominant karakter: Dr. House (2.475 satır, %34)",
            "13.239 tıbbi varlık (Symptom, Test, Drug, Procedure, Disease, Organ)",
            "Veri kalitesi problemi: 218 niyet varyantı, 249 duygu varyantı, 241 konuşmacı varyantı",
        ],
        image_path=FIGURES_DIR / "eda_speaker_counts.png",
    )

    # 4. Ön İşleme
    add_content_slide(
        prs,
        "Ön İşleme Pipeline'ı",
        bullets=[
            "Türkçe-güvenli lowercase (İ→i, I→ı)",
            "Unicode NFC normalizasyonu + noktalama temizliği (tire korunur)",
            "Rakam normalleştirme (\\d+ → 'sayi')",
            "148 Türkçe stopword eleme",
            "Etiket normalizasyonu: Top-N + 'diğer' stratejisi",
            "Episode-bazlı train/val/test split (data leakage önlemi)",
            "TF-IDF: word (1-2 gram) + char_wb (3-5 gram) → FeatureUnion, 35K özellik",
        ],
        image_path=FIGURES_DIR / "eda_label_distributions.png",
    )

    # 5. Modelleme - Klasik ML
    add_table_slide(
        prs,
        "Klasik Makine Öğrenmesi Sonuçları (Test)",
        headers=["Görev", "En İyi Model", "Accuracy", "Macro F1", "Weighted F1"],
        rows=[
            ["Niyet", "LogReg", "0.386", "0.264", "0.400"],
            ["Duygu", "LinearSVC", "0.405", "0.199", "0.420"],
            ["Alaycılık", "LogReg", "0.912", "0.570", "0.913"],
            ["Teşhis Aşaması", "LogReg", "0.288", "0.263", "0.278"],
            ["Konuşmacı", "LogReg", "0.235", "0.157", "0.260"],
        ],
        notes="TF-IDF (word+char) · class_weight='balanced' · 5-fold CV sonucu seçildi",
    )

    # 6. BERT Sonuçları
    add_table_slide(
        prs,
        "Türkçe BERT (dbmdz/bert-base-turkish-cased) Sonuçları",
        headers=["Görev", "Accuracy", "Macro F1", "Weighted F1", "Eğitim Süresi"],
        rows=[
            ["Niyet", "0.604", "0.317", "0.548", "58 sn"],
            ["Duygu", "0.601", "0.197", "0.528", "56 sn"],
            ["Alaycılık", "0.953", "0.637", "0.940", "59 sn"],
            ["Teşhis Aşaması", "0.382", "0.332", "0.342", "56 sn"],
            ["Konuşmacı", "0.395", "0.129", "0.316", "56 sn"],
        ],
        notes="RTX 4070 Ti Super · batch=16 · 3 epoch · FP16 · lr=2e-5",
    )

    # 7. Karşılaştırma - Accuracy
    add_content_slide(
        prs,
        "Klasik ML vs BERT — Accuracy",
        bullets=[
            "BERT tüm 5 görevde klasik ML'i accuracy'de geçti",
            "En büyük kazanımlar: Niyet (+22 puan), Duygu (+20 puan), Konuşmacı (+16 puan)",
            "Alaycılık accuracy %95'e ulaştı (dengesiz dağılıma rağmen)",
        ],
        image_path=FIGURES_DIR / "compare_accuracy.png",
    )

    # 8. Karşılaştırma - Macro F1
    add_content_slide(
        prs,
        "Klasik ML vs BERT — Macro F1",
        bullets=[
            "Macro F1 daha adil metrik (sınıf dengesizliği bağışık)",
            "BERT üç görevde klasikten belirgin üstün: Niyet, Alaycılık, Teşhis Aşaması",
            "Duygu ve Konuşmacı görevlerinde BERT ağır çoğunluk sınıfına meyilli",
            "Veri dengesizliği macro F1'i düşürdü (Emotion'da 'nötr' %43)",
        ],
        image_path=FIGURES_DIR / "compare_macro_f1.png",
    )

    # 9. NER
    add_table_slide(
        prs,
        "Tıbbi Varlık Tanıma (Rule-based NER)",
        headers=["Varlık Türü", "Sözlük Boyutu", "Örnek"],
        rows=[
            ["Symptom", "1.174", "nöbet, afazi, ağrı"],
            ["Test", "600", "BT, MRI, lomber ponksiyon"],
            ["Drug", "463", "interferon, aspirin"],
            ["Procedure", "382", "Ommaya rezervuarı"],
            ["Disease", "1.234", "nörosistiserkozis, lupus"],
            ["Organ", "231", "beyin, kalp, akciğer"],
        ],
        notes="Test metrikleri: Precision=0.24 · Recall=0.21 · F1=0.22 · Baseline; BERT token classification önerilen next-step",
    )

    # 10. Dr. House Chatbot
    add_content_slide(
        prs,
        "Dr. House Chatbot (Retrieval Tabanlı)",
        bullets=[
            "Kullanıcı mesajı → TF-IDF + cosine similarity → House replikleri",
            "2.045 House cümlesi üzerinde retrieval (train set)",
            "Alaycılık seviyesine göre replik tercihi",
            "Rastgele House-tarzı giriş ile sunum",
            "Örnek: 'Hastamın başı ağrıyor' → 'Herkes yalan söyler...' + benzer replik + bölüm referansı",
        ],
    )

    # 11. Gradio Demo
    add_content_slide(
        prs,
        "Gradio Canlı Demo (localhost:7860)",
        bullets=[
            "🔍 Metin Analizi — tüm sınıflandırıcılar + NER yan yana",
            "💬 Dr. House Bot — sohbet arayüzü + alaycılık slider'ı",
            "📊 Veri Keşfi — istatistikler + EDA grafikleri galerisi",
            "📈 Model Karşılaştırma — confusion matrix galerisi + metrik tabloları",
            "ℹ️ Hakkında — etik feragatname",
            "Komut: python scripts/launch_app.py",
        ],
    )

    # 12. Etik
    add_content_slide(
        prs,
        "Etik Değerlendirme",
        bullets=[
            "Kurgusal kaynak: House MD bir TV dizisidir — tıbbi doğruluk değil dramaturji hedefi",
            "Dr. House Bot gerçek hekim taklidi yapmaz; sadece retrieval tabanlı karakter simülasyonu",
            "Alaycılık modeli yalnızca dizi bağlamında öğrendi — farklı alanlara genellemez",
            "Veri önyargısı: karakter dağılımı dengesiz (House 2.475 vs Masters 94)",
            "Tüm kod ve modeller açık kaynak (MIT) → şeffaflık",
            "Sistem çıktıları ASLA tıbbi karar vermek için kullanılmamalıdır",
        ],
    )

    # 13. Sonuç
    add_content_slide(
        prs,
        "Sonuç & Gelecek Çalışmalar",
        bullets=[
            "Türkçe tıbbi diyalog NLP'si sınırlı kaynakla da anlamlı sonuçlar verebiliyor",
            "BERT, 3 epoch'ta klasik ML'i accuracy'de 5 görevin tümünde geçti",
            "Sözlük tabanlı NER yalnızca bir baseline — token-classification BERT gerekli",
            "Retrieval chatbot karakter sesini iyi yakalıyor; LLM tabanlı üretici model ileri adım",
            "Etik ve güvenlik feragatnamesi kritik",
            "Tüm kod, modeller, rapor ve sunum: GitHub'da",
        ],
    )

    # 14. Teşekkürler
    layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(layout)
    tx = slide.shapes.add_textbox(Inches(0.5), Inches(2.5), prs.slide_width - Inches(1), Inches(1.5))
    tf = tx.text_frame
    tf.text = "Teşekkürler"
    _set_title_style(tf, size=64)
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER

    tx = slide.shapes.add_textbox(Inches(0.5), Inches(4.2), prs.slide_width - Inches(1), Inches(1))
    tf = tx.text_frame
    tf.text = "Sorular?"
    _set_title_style(tf, color=ACCENT_COLOR, size=36)
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER

    out = ROOT / "presentation" / "Sunum_Burak_Can_Muhammed_Enes_Bal.pptx"
    prs.save(str(out))
    print(f"Sunum kaydedildi: {out}")
    return out


if __name__ == "__main__":
    build()
