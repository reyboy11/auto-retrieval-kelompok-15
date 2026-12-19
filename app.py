
import streamlit as st
import pandas as pd
import altair as alt
import time
from pathlib import Path
from src.retrieval import RetrievalEngine, load_dataset

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Auto Retrieval | Kelompok 15",
    page_icon="🚗",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATA = BASE_DIR / "data/raw/dataset_otomotif_antaranews.csv"
OUTPUT = BASE_DIR / "outputs"

# ==========================================
# 2. LOAD DATASET DAN ENGINE
# ==========================================

@st.cache_data
def get_data():
    return load_dataset(DATA)


@st.cache_resource
def get_engine():
    return RetrievalEngine(get_data())


df = get_data()
engine = get_engine()

if "search_history" not in st.session_state:
    st.session_state.search_history = []

# ==========================================
# 3. HEADER
# ==========================================

st.title("🚗 Auto Retrieval")
st.caption(
    "Automotive News Intelligence | "
    "Kelompok 15 | Korpus ANTARA News"
)

st.markdown(
    "Sistem temu kembali informasi berita otomotif "
    "menggunakan pendekatan lexical, semantic, dan hybrid retrieval."
)

# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.header("Pengaturan pencarian")

    method = st.selectbox(
        "Metode",
        [
            "Hybrid RRF",
            "BM25",
            "TF-IDF",
            "Semantic Search"
        ]
    )

    categories = [
        "Semua"
    ] + sorted(df["kategori"].dropna().unique().tolist())

    category = st.selectbox(
        "Kategori",
        categories
    )

    top_k = st.slider(
        "Jumlah hasil",
        min_value=5,
        max_value=20,
        value=10
    )

    st.divider()

    st.metric(
        "Jumlah artikel",
        len(df)
    )

    st.caption(
        "Semantic Search dan Hybrid memerlukan "
        "model Sentence Transformers."
    )

# ==========================================
# 5. NAVIGASI HALAMAN
# ==========================================

tab_search, tab_compare, tab_eval, tab_analytics, tab_history, tab_about = st.tabs(
    [
        "🔎 Pencarian",
        "⚖️ Bandingkan Metode",
        "📈 Evaluasi",
        "📊 Analitik Korpus",
        "🕘 Riwayat",
        "ℹ️ Tentang"
    ]
)

# ==========================================
# 6. HALAMAN PENCARIAN
# ==========================================

with tab_search:

    st.subheader("Pencarian Berita Otomotif")

    query = st.text_input(
        "Masukkan kata kunci atau pertanyaan",
        placeholder="Contoh: perkembangan mobil listrik dan baterai"
    )

    if st.button("🔍 Cari berita", type="primary") and query.strip():

        try:

            with st.spinner("Memproses pencarian..."):

                start = time.perf_counter()

                results = engine.search(
                    query,
                    method,
                    top_k,
                    category
                )

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

            st.caption(
                f"{len(results)} hasil ditampilkan · "
                f"waktu pencarian: {elapsed:.1f} ms"
            )

            # Simpan riwayat
            st.session_state.search_history.insert(
                0,
                {
                    "Query": query,
                    "Metode": method,
                    "Kategori": category,
                    "Jumlah hasil": len(results),
                    "Waktu (ms)": round(elapsed, 2)
                }
            )

            st.session_state.search_history = (
                st.session_state.search_history[:30]
            )

            if results.empty:

                st.info(
                    "Tidak ada hasil untuk kombinasi query dan filter tersebut."
                )

            else:

                # DOWNLOAD CSV
                csv_data = results.to_csv(
                    index=False
                ).encode("utf-8-sig")

                st.download_button(
                    label="📥 Download Hasil Pencarian (CSV)",
                    data=csv_data,
                    file_name="hasil_pencarian_otomotif.csv",
                    mime="text/csv"
                )

                st.divider()

                # Tampilkan hasil
                for rank, (_, row) in enumerate(
                    results.iterrows(),
                    start=1
                ):

                    with st.container(border=True):

                        st.markdown(
                            f"**{rank}. [{row['title']}]({row['url']})**"
                        )

                        st.caption(
                            f"ID: {row['doc_id']} · "
                            f"Kategori: {row['kategori']} · "
                            f"Skor {method}: {row['score']:.5f}"
                        )

                        st.write(
                            str(row["snippet"])
                        )

                        st.caption(
                            f"Crawled: {row['crawl_date']}"
                        )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan saat pencarian: {e}"
            )

# ==========================================
# 7. HALAMAN PERBANDINGAN METODE
# ==========================================

with tab_compare:

    st.subheader("Perbandingan Empat Metode Retrieval")

    q2 = st.text_input(
        "Masukkan query untuk perbandingan",
        key="compare_query",
        placeholder="Contoh: kendaraan listrik ramah lingkungan"
    )

    if st.button("⚖️ Bandingkan Empat Metode") and q2.strip():

        methods = [
            "TF-IDF",
            "BM25",
            "Semantic Search",
            "Hybrid RRF"
        ]

        for start_idx in [0, 2]:

            cols = st.columns(2)

            for col, m in zip(
                cols,
                methods[start_idx:start_idx + 2]
            ):

                with col:

                    st.markdown(f"### {m}")

                    try:

                        res = engine.search(
                            q2,
                            m,
                            5,
                            category
                        )

                        if res.empty:

                            st.info("Tidak ada hasil.")

                        else:

                            st.dataframe(
                                res[
                                    [
                                        "doc_id",
                                        "title",
                                        "kategori",
                                        "score"
                                    ]
                                ],
                                hide_index=True,
                                use_container_width=True
                            )

                    except Exception as e:

                        st.error(
                            f"Metode {m} gagal: {e}"
                        )

# ==========================================
# 8. HALAMAN EVALUASI
# ==========================================

with tab_eval:

    st.subheader("Evaluation Dashboard")

    st.write(
        "Perbandingan performa metode berdasarkan "
        "hasil eksperimen notebook."
    )

    summary_file = OUTPUT / "evaluation_summary.csv"
    detail_file = OUTPUT / "evaluation_detail.csv"

    if summary_file.exists():

        # Baca ringkasan evaluasi dengan dukungan format CSV
        summary = pd.read_csv(summary_file)

        # Jadikan kolom method sebagai index jika tersedia.
        if "method" in summary.columns:
            summary = summary.set_index("method")
        elif len(summary.columns) > 0 and str(summary.columns[0]).startswith("Unnamed"):
            summary = summary.set_index(summary.columns[0])
            summary.index.name = "method"

        metric_columns = ["P@5", "R@5", "MRR", "MAP@5", "nDCG@5"]
        missing_metrics = [
            col for col in metric_columns if col not in summary.columns
        ]

        st.markdown("### Ringkasan Evaluasi")

        if missing_metrics:
            st.error(
                "Kolom metrik berikut tidak ditemukan dalam "
                f"evaluation_summary.csv: {', '.join(missing_metrics)}"
            )
        else:
            for col in metric_columns:
                summary[col] = pd.to_numeric(
                    summary[col], errors="coerce"
                )

            st.dataframe(
                summary[metric_columns].style.format("{:.4f}"),
                use_container_width=True
            )

            # Download ringkasan evaluasi
            download_summary = summary.reset_index()
            st.download_button(
                "📥 Download Ringkasan Evaluasi",
                data=download_summary.to_csv(index=False).encode("utf-8-sig"),
                file_name="evaluation_summary.csv",
                mime="text/csv"
            )

            st.markdown("### Grafik Perbandingan")

            # Siapkan data dalam format long agar setiap metrik
            # ditampilkan berdampingan (grouped bar), bukan ditumpuk.
            chart_data = summary[metric_columns].copy()
            chart_data = chart_data.dropna(how="all")
            chart_data.index.name = "Metode"
            chart_data = (
                chart_data
                .reset_index()
                .melt(
                    id_vars="Metode",
                    var_name="Metrik",
                    value_name="Nilai"
                )
                .dropna(subset=["Nilai"])
            )

            if not chart_data.empty:
                comparison_chart = (
                    alt.Chart(chart_data)
                    .mark_bar()
                    .encode(
                        x=alt.X(
                            "Metode:N",
                            title="Metode Retrieval",
                            axis=alt.Axis(labelAngle=0)
                        ),
                        xOffset=alt.XOffset("Metrik:N"),
                        y=alt.Y(
                            "Nilai:Q",
                            title="Nilai Evaluasi",
                            scale=alt.Scale(domain=[0, 1])
                        ),
                        color=alt.Color(
                            "Metrik:N",
                            title="Metrik Evaluasi"
                        ),
                        tooltip=[
                            alt.Tooltip("Metode:N", title="Metode"),
                            alt.Tooltip("Metrik:N", title="Metrik"),
                            alt.Tooltip(
                                "Nilai:Q",
                                title="Nilai",
                                format=".4f"
                            )
                        ]
                    )
                    .properties(height=450)
                )

                st.altair_chart(
                    comparison_chart,
                    use_container_width=True
                )
            else:
                st.info("Tidak ada data metrik yang dapat divisualisasikan.")

        # Detail evaluasi
        if detail_file.exists():

            detail = pd.read_csv(detail_file)

            with st.expander(
                "Lihat Detail Evaluasi Per Query"
            ):

                st.dataframe(
                    detail,
                    hide_index=True,
                    use_container_width=True
                )

                st.download_button(
                    "📥 Download Detail Evaluasi",
                    data=detail.to_csv(
                        index=False
                    ).encode("utf-8-sig"),
                    file_name="evaluation_detail.csv",
                    mime="text/csv"
                )

        st.caption(
            "Hasil evaluasi merupakan hasil eksperimen awal "
            "berdasarkan qrels yang digunakan."
        )

    else:

        st.warning(
            "File evaluation_summary.csv belum ditemukan. "
            "Jalankan notebook evaluasi terlebih dahulu."
        )

# ==========================================
# 9. HALAMAN ANALITIK KORPUS
# ==========================================

with tab_analytics:

    st.subheader("Analitik Korpus Berita")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Jumlah Artikel",
        len(df)
    )

    col2.metric(
        "Jumlah Kategori",
        df["kategori"].nunique()
    )

    avg_words = (
        df["content"]
        .fillna("")
        .str.split()
        .str.len()
        .mean()
    )

    col3.metric(
        "Rata-rata Kata",
        round(avg_words, 1)
    )

    st.divider()

    counts = (
        df["kategori"]
        .value_counts()
        .rename_axis("kategori")
        .reset_index(name="jumlah")
    )

    st.markdown("### Distribusi Kategori")

    st.bar_chart(
        counts.set_index("kategori")
    )

    st.dataframe(
        counts,
        hide_index=True,
        use_container_width=True
    )

    st.markdown("### Informasi Dataset")

    st.write(
        {
            "Jumlah dokumen": len(df),
            "Tanggal crawling awal": str(df["crawl_date"].min()),
            "Tanggal crawling akhir": str(df["crawl_date"].max())
        }
    )

# ==========================================
# 10. HALAMAN RIWAYAT PENCARIAN
# ==========================================

with tab_history:

    st.subheader("Riwayat Pencarian")

    if st.session_state.search_history:

        history_df = pd.DataFrame(
            st.session_state.search_history
        )

        st.dataframe(
            history_df,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "📥 Download Riwayat Pencarian",
            data=history_df.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="search_history.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Hapus Riwayat"):

            st.session_state.search_history = []

            st.rerun()

    else:

        st.info(
            "Belum ada riwayat pencarian pada sesi ini."
        )

# ==========================================
# 11. HALAMAN TENTANG
# ==========================================

with tab_about:

    st.subheader("Tentang Proyek")

    st.write(
        """
        Auto Retrieval merupakan prototipe sistem
        Temu Kembali Informasi untuk menelusuri
        300 artikel berita otomotif ANTARA News.

        Sistem ini mengimplementasikan empat pendekatan:

        1. TF-IDF
        2. BM25
        3. Semantic Search berbasis Sentence Transformers
        4. Hybrid Retrieval menggunakan Reciprocal Rank Fusion
        """
    )

    st.markdown(
        "**Kelompok 15 · M. Raihan Abdi**"
    )

    st.divider()

    st.warning(
        "Skor retrieval bukan ukuran kebenaran informasi. "
        "Kualitas ranking perlu dievaluasi menggunakan "
        "query uji dan penilaian relevansi yang tervalidasi."
    )

    st.caption(
        "Automotive News Intelligence System"
    )
 