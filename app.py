import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from database import save_dataset, load_dataset
from algorithms import prepare_target, run_models, make_interpretation

st.set_page_config(
    page_title="Healthcare Classification | Kelompok 1",
    page_icon="🏥",
    layout="wide",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 14%, rgba(2, 132, 199, 0.16), transparent 36%),
        radial-gradient(circle at 90% 18%, rgba(13, 148, 136, 0.15), transparent 38%),
        radial-gradient(circle at 50% 100%, rgba(56, 189, 248, 0.10), transparent 45%),
        linear-gradient(180deg, #F8FAFC 0%, #E2E8F0 100%);
    background-attachment: fixed;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}

[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}

.hero-banner {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(15, 118, 110, 0.92) 100%);
    color: #FFFFFF;
    padding: 22px 26px;
    border-radius: 18px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    box-shadow: 0 14px 32px rgba(15, 23, 42, 0.14);
    margin-bottom: 14px;
}

.hero-banner h1 {
    margin: 0 0 4px 0;
    font-size: 1.65rem;
    font-weight: 700;
    color: #FFFFFF;
}

.hero-banner p {
    margin: 0;
    color: #CCFBF1;
    font-size: 0.95rem;
}

[data-testid="stMetric"],
[data-testid="stForm"],
div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(15, 23, 42, 0.08);
    border-radius: 16px;
    box-shadow: 0 8px 22px rgba(15, 23, 42, 0.05);
}

[data-testid="stMetric"] {
    padding: 14px 18px;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(135deg, #0284C7 0%, #0D9488 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    box-shadow: 0 6px 16px rgba(2, 132, 199, 0.22);
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    filter: brightness(1.06);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero-banner">
        <h1>🏥 Website Analisis Data dan Klasifikasi Kesehatan</h1>
        <p>Proyek Kelompok 1 | Nisfiya • Cherrien • Vepie</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.info("Aplikasi pembelajaran data mining. Hasil klasifikasi bukan diagnosis atau rekomendasi medis.")


@st.cache_data(show_spinner=False)
def get_cached_models(df_data: pd.DataFrame, target: str):
    return run_models(df_data, target)


df = load_dataset()
if df.empty:
    # Jika database belum dibuat, baca dataset bawaan folder dataset.
    try:
        df = pd.read_csv(Path(__file__).parent / "dataset" / "healthcare_dataset.csv")
        save_dataset(df)
    except Exception:
        df = pd.DataFrame()

with st.sidebar:
    st.header("Navigasi")
    menu = st.radio("Pilih halaman", [
        "Dashboard", "Dataset", "Analisis Data", "Interpretasi Data",
        "Preprocessing", "Klasifikasi C4.5", "Klasifikasi Naive Bayes",
        "Evaluasi Model", "Kesimpulan"
    ])
    st.divider()
    st.write("**Dataset aktif:** Healthcare Dataset")
    st.write("**Target utama:** Medical Condition")
    if not df.empty:
        possible_targets = [c for c in ["Medical Condition", "Test Results"] if c in df.columns]
        if not possible_targets:
            possible_targets = [c for c in ["target", "condition", "num", "output"] if c in df.columns]
        if possible_targets:
            default_idx = possible_targets.index("Medical Condition") if "Medical Condition" in possible_targets else 0
            selected_target = st.selectbox("Kolom target klasifikasi", possible_targets, index=default_idx)
        else:
            selected_target = None
    else:
        selected_target = None

if menu == "Dashboard":
    st.subheader("Dashboard Utama")
    if df.empty:
        st.warning("Dataset belum ditemukan. Silakan upload CSV pada menu Dataset.")
    else:
        target_col, y = prepare_target(df, selected_target)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total data", f"{len(df):,}")
        c2.metric("Jumlah atribut", len(df.columns))
        c3.metric("Jumlah kategori kondisi", df["Medical Condition"].nunique() if "Medical Condition" in df else "-")
        c4.metric("Nilai kosong", int(df.isna().sum().sum()))
        if "Medical Condition" in df.columns:
            counts = df["Medical Condition"].value_counts().rename_axis("Kondisi").reset_index(name="Jumlah")
            st.plotly_chart(
                px.bar(counts, x="Kondisi", y="Jumlah", title="Distribusi Medical Condition", text="Jumlah"),
                use_container_width=True,
            )
        if "Test Results" in df.columns:
            counts2 = df["Test Results"].value_counts().rename_axis("Hasil Tes").reset_index(name="Jumlah")
            st.plotly_chart(
                px.pie(counts2, names="Hasil Tes", values="Jumlah", title="Distribusi Test Results"),
                use_container_width=True,
            )
        st.write("**Pratinjau data**")
        st.dataframe(
            df.drop(columns=[c for c in ["Nama", "Doctor", "Hospital", "Room Number"] if c in df.columns]).head(10),
            use_container_width=True,
        )

elif menu == "Dataset":
    st.subheader("Dataset Healthcare")
    st.markdown("Dataset yang kamu kirim sudah dimasukkan ke proyek. Kamu juga dapat menggantinya dengan CSV lain.")
    st.write(f"Dataset aktif: **{len(df):,} baris** dan **{len(df.columns)} kolom**." if not df.empty else "Belum ada dataset.")
    uploaded = st.file_uploader("Upload file CSV", type=["csv"])
    if uploaded:
        try:
            new_df = pd.read_csv(uploaded, sep=None, engine="python")
            st.write("Preview:")
            st.dataframe(new_df.head(10), use_container_width=True)
            if st.button("Gunakan dataset ini", type="primary"):
                save_dataset(new_df)
                st.cache_data.clear()
                st.success("Dataset berhasil diganti.")
                st.rerun()
        except Exception as e:
            st.error(f"CSV tidak dapat dibaca: {e}")
    if not df.empty:
        st.write("**Nama kolom:**")
        st.code(", ".join(map(str, df.columns)))
        st.dataframe(
            df.drop(columns=[c for c in ["Nama", "Doctor", "Hospital", "Room Number"] if c in df.columns]).head(20),
            use_container_width=True,
        )

elif menu == "Analisis Data":
    st.subheader("Analisis Data")
    if df.empty:
        st.warning("Dataset belum tersedia.")
    else:
        st.write(f"Dataset terdiri dari **{df.shape[0]:,} baris** dan **{df.shape[1]} kolom**.")
        a, b, c = st.columns(3)
        a.metric("Baris", f"{df.shape[0]:,}")
        b.metric("Kolom", df.shape[1])
        c.metric("Duplikat", int(df.duplicated().sum()))
        st.markdown("#### Statistik deskriptif")
        st.dataframe(df.describe(include="all").T, use_container_width=True)
        st.markdown("#### Nilai kosong")
        st.dataframe(df.isna().sum().rename("Jumlah kosong").to_frame(), use_container_width=True)
        if "Age" in df.columns:
            st.plotly_chart(px.histogram(df, x="Age", nbins=20, title="Distribusi Usia Pasien"), use_container_width=True)
        for col, title in [
            ("Medical Condition", "Distribusi Kondisi Medis"),
            ("Test Results", "Distribusi Hasil Pemeriksaan"),
            ("Admission Type", "Distribusi Jenis Rawat"),
            ("Gender", "Distribusi Jenis Kelamin"),
        ]:
            if col in df.columns:
                counts = df[col].value_counts().rename_axis(title).reset_index(name="Jumlah")
                st.plotly_chart(px.bar(counts, x=title, y="Jumlah", title=title, text="Jumlah"), use_container_width=True)

elif menu == "Interpretasi Data":
    st.subheader("Interpretasi Data")
    if df.empty:
        st.warning("Dataset belum tersedia.")
    else:
        target_col, y = prepare_target(df, selected_target)
        st.markdown(make_interpretation(df, target_col, y))
        if "Medical Condition" in df.columns:
            top = df["Medical Condition"].value_counts()
            st.write(f"Kategori kondisi medis terbanyak adalah **{top.index[0]}** sebanyak **{top.iloc[0]:,} data**.")
            st.write("Interpretasi: distribusi kategori menunjukkan komposisi kondisi medis dalam dataset. Jumlah data yang besar pada suatu kategori tidak otomatis berarti kondisi tersebut paling berisiko pada populasi umum.")
        if "Test Results" in df.columns:
            test_counts = df["Test Results"].value_counts()
            st.write(f"Hasil pemeriksaan yang paling banyak tercatat adalah **{test_counts.index[0]}** sebanyak **{test_counts.iloc[0]:,} data**.")
        st.caption("Interpretasi bersifat deskriptif berdasarkan dataset, bukan kesimpulan klinis.")

elif menu == "Preprocessing":
    st.subheader("Preprocessing")
    if df.empty:
        st.warning("Dataset belum tersedia.")
    else:
        st.write("**Pemeriksaan dataset asli**")
        st.write(f"- Data awal: {len(df):,} baris")
        st.write(f"- Baris duplikat: {df.duplicated().sum():,}")
        st.write(f"- Nilai kosong: {df.isna().sum().sum():,}")
        st.write(f"- Target yang dipilih: {selected_target}")
        st.markdown("""
        **Langkah preprocessing saat pemodelan:**
        1. Menghapus baris duplikat.
        2. Memisahkan atribut prediktor dan target.
        3. Mengeluarkan kolom identitas/administratif ber-cardinality tinggi seperti Nama, Dokter, Rumah Sakit, nomor kamar, dan tanggal masuk/keluar agar tidak menjadi prediktor.
        4. Mengisi nilai kosong numerik menggunakan median dan kategorikal menggunakan modus dari data training.
        5. Mengubah atribut kategorikal menjadi one-hot encoding untuk Naive Bayes.
        6. Membagi data menjadi 80% training dan 20% testing dengan random state 42.
        """)
        st.write("Kolom yang digunakan sebagai kandidat prediktor:")
        excluded = {"nama", "name", "doctor", "hospital", "room number", "date of admission", "discharge date", "patient id", "id"}
        features = [c for c in df.columns if c != selected_target and str(c).strip().lower() not in excluded]
        st.code(", ".join(features))

elif menu in ["Klasifikasi C4.5", "Klasifikasi Naive Bayes", "Evaluasi Model", "Kesimpulan"]:
    if df.empty:
        st.warning("Dataset belum tersedia.")
    elif not selected_target:
        st.error("Kolom target tidak ditemukan.")
    else:
        with st.spinner("Melatih model berdasarkan dataset..."):
            try:
                results = get_cached_models(df, selected_target)
            except Exception as e:
                results = None
                st.error(f"Model gagal dijalankan: {e}")
        if results:
            if menu in ["Klasifikasi C4.5", "Klasifikasi Naive Bayes"]:
                model_name = "C4.5" if menu == "Klasifikasi C4.5" else "Naive Bayes"
                r = results[model_name]
                st.subheader(f"Hasil Klasifikasi {model_name}")
                st.write(f"Target: **{selected_target}** | Training: **{r['n_train']:,}** | Testing: **{r['n_test']:,}**")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Accuracy", f"{r['accuracy']:.2%}")
                m2.metric("Precision", f"{r['precision']:.2%}")
                m3.metric("Recall", f"{r['recall']:.2%}")
                m4.metric("F1-score", f"{r['f1']:.2%}")
                st.markdown("#### Confusion Matrix")
                st.dataframe(
                    pd.DataFrame(r["cm"], index=[f"Aktual {x}" for x in r["labels"]], columns=[f"Prediksi {x}" for x in r["labels"]]),
                    use_container_width=True,
                )
                st.markdown("#### Classification Report")
                st.dataframe(pd.DataFrame(r["report"]).T, use_container_width=True)
                if model_name == "C4.5":
                    st.markdown("#### Pohon keputusan")
                    st.code(r["tree_text"][:15000] or "Pohon keputusan tidak tersedia.")
            elif menu == "Evaluasi Model":
                st.subheader("Evaluasi dan Perbandingan Model")
                st.caption(f"Target klasifikasi: {selected_target}. Evaluasi dilakukan pada data testing.")
                rows = []
                for name, r in results.items():
                    rows.append({
                        "Algoritma": name,
                        "Accuracy": r["accuracy"],
                        "Precision": r["precision"],
                        "Recall": r["recall"],
                        "F1-score": r["f1"],
                    })
                    st.markdown(f"**Confusion Matrix – {name}**")
                    st.dataframe(
                        pd.DataFrame(r["cm"], index=[f"Aktual {x}" for x in r["labels"]], columns=[f"Prediksi {x}" for x in r["labels"]]),
                        use_container_width=True,
                    )
                comp = pd.DataFrame(rows)
                st.dataframe(comp.style.format({c: "{:.3f}" for c in comp.columns[1:]}), use_container_width=True)
                st.plotly_chart(
                    px.bar(comp.melt(id_vars="Algoritma"), x="variable", y="value", color="Algoritma", barmode="group", title="Perbandingan metrik evaluasi"),
                    use_container_width=True,
                )
            else:
                st.subheader("Kesimpulan")
                best = max(results, key=lambda k: results[k]["f1"])
                st.write(f"Berdasarkan pengujian pada data testing, nilai F1-score macro tertinggi diperoleh oleh **{best}** ({results[best]['f1']:.2%}).")
                st.write("Pemilihan model sebaiknya mempertimbangkan accuracy, precision, recall, dan F1-score secara bersama-sama. Kesimpulan akhir harus disesuaikan dengan hasil aktual yang tampil pada website.")
                st.warning("Dataset ini bukan dataset khusus penyakit jantung. Jangan menyebut hasilnya sebagai prediksi penyakit jantung.")

st.divider()
st.caption("Proyek Data Mining | Kelompok 1 - Klasifikasi")