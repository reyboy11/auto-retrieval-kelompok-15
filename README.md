# Auto Retrieval — Kelompok 15

Prototipe Information Retrieval untuk 300 artikel berita otomotif ANTARA News.

## Metode
- TF-IDF
- BM25
- Semantic Search menggunakan `intfloat/multilingual-e5-small`
- Hybrid RRF (BM25 + Semantic)

## Fitur
- Pencarian query bebas
- Filter kategori
- Perbandingan metode
- Analitik distribusi korpus
- Cuplikan dokumen dan tautan sumber

## Menjalankan aplikasi
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Model embedding akan diunduh saat pertama kali Semantic Search/Hybrid dipakai. Untuk BM25 dan TF-IDF, model embedding tidak diperlukan.

## Evaluasi yang valid
Isi `data/evaluation/queries_template.csv`, lalu lakukan penilaian dokumen untuk setiap query dan simpan dalam format `qrels_template.csv` dengan nilai:
- 0 = tidak relevan
- 1 = relevan sebagian
- 2 = sangat relevan

Jangan mengklaim hasil evaluasi sebelum qrels dinilai. Jangan membuat ground truth dari skor metode yang sedang diuji karena menimbulkan circular evaluation.

## Batasan
Dataset berisi 300 artikel yang dikumpulkan dalam rentang waktu singkat. Dataset cocok untuk eksperimen pencarian, tetapi tidak mewakili tren berita jangka panjang. Kategori merupakan label hasil crawling dan bukan anotasi topik yang diverifikasi independen.
