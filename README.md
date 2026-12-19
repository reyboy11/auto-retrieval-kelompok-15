# Auto Retrieval — Automotive News Intelligence

Aplikasi temu kembali informasi (*Information Retrieval*) untuk menelusuri koleksi berita otomotif ANTARA News. Proyek ini membandingkan pendekatan pencarian leksikal, semantik, dan gabungan melalui antarmuka Streamlit.

## Akses Aplikasi

- **Dashboard Streamlit:** https://auto-retrieval-kelompok-15-yhfrymocxyxruqt2isagtn.streamlit.app/
- **GitHub Repository:** https://github.com/reyboy11/auto-retrieval-kelompok-15
- **Google Colab:** https://colab.research.google.com/drive/1nYSU9qhEL_6NMa5Q4gueuNBCHV6zWvCk?usp=sharing

## Identitas Pengembang

| Keterangan | Informasi |
|---|---|
| Nama | M. Raihan Abdi |
| NIM | 202310370311474 |
| Mata Kuliah | Temu Kembali Informasi |
| Sumber Data | ANTARA News |
| Jumlah Dokumen | 300 artikel |

## Fitur Aplikasi

- Pencarian berita berdasarkan kata kunci atau pertanyaan.
- Pilihan metode retrieval dan filter kategori.
- Pengaturan jumlah hasil pencarian.
- Perbandingan empat metode retrieval.
- Analitik distribusi kategori dan ringkasan korpus.
- Tampilan judul, kategori, snippet, skor, ID dokumen, dan tautan sumber.
- Riwayat pencarian dan evaluasi sistem.

## Metode Retrieval

1. **TF-IDF:** Pemeringkatan berdasarkan bobot istilah.
2. **BM25:** Pemeringkatan leksikal dengan mempertimbangkan frekuensi istilah dan panjang dokumen.
3. **Semantic Search:** Pencarian berdasarkan kemiripan embedding teks menggunakan Sentence Transformers.
4. **Hybrid RRF:** Penggabungan peringkat BM25 dan Semantic Search menggunakan Reciprocal Rank Fusion.

## Hasil Evaluasi

Evaluasi dilakukan menggunakan 20 query, empat metode, dan lima metrik pada batas lima hasil teratas (K=5).

| Metode | P@5 | R@5 | MRR | MAP@5 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| **Hybrid RRF** | **0,8100** | **0,5924** | **1,0000** | **0,7718** | **0,7749** |
| Semantic Search | 0,7600 | 0,5375 | 0,9292 | 0,7207 | 0,7389 |
| TF-IDF | 0,7100 | 0,5187 | 0,9000 | 0,6465 | 0,6771 |
| BM25 | 0,7100 | 0,5175 | 0,9250 | 0,6568 | 0,6397 |

Berdasarkan eksperimen tersebut, Hybrid RRF memperoleh nilai tertinggi pada seluruh metrik. Hasil ini berlaku pada korpus, query, qrels, dan konfigurasi pengujian yang digunakan.

## Struktur Proyek

```text
TUBES_IR_KELOMPOK_15/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── raw/
│   └── evaluation/
├── src/
│   ├── retrieval.py
│   └── evaluation.py
├── notebooks/
│   └── 01_auto_retrieval_starter.ipynb
├── outputs/
└── laporan/
```

## Instalasi dan Menjalankan Aplikasi

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
streamlit run app.py
```

Model embedding dapat memerlukan unduhan pada penggunaan pertama fitur Semantic Search atau Hybrid RRF.

## Metrik Evaluasi

- **Precision@5:** Proporsi dokumen relevan pada lima hasil teratas.
- **Recall@5:** Proporsi seluruh dokumen relevan yang ditemukan pada lima hasil teratas.
- **MRR:** Rata-rata kebalikan peringkat dokumen relevan pertama.
- **MAP@5:** Rata-rata Average Precision hingga peringkat kelima.
- **nDCG@5:** Kualitas urutan hasil dengan mempertimbangkan tingkat relevansi dan posisi dokumen.

## Keterbatasan

- Jumlah dokumen dan query uji masih terbatas.
- Hasil retrieval dipengaruhi kualitas query, korpus, model embedding, dan anotasi relevansi.
- Skor mentah dari metode berbeda tidak selalu memiliki skala yang sebanding.
- Waktu pemrosesan semantic dipengaruhi pemuatan model dan sumber daya perangkat.

---

**Pengembang: M. Raihan Abdi**  
**NIM: 202310370311474**
