
import json
import joblib
import pandas as pd
import streamlit as st

# ============================================================
# KONFIGURASI APLIKASI
# ============================================================

st.set_page_config(
    page_title="Prediksi Cardiovascular",
    page_icon="",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

/* General */
.stApp {
    background-color: #F7F8F5;
    color: #29332D;
}

.block-container {
    max-width: 1050px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* Typography */
h1, h2, h3 {
    color: #244C3A !important;
    font-weight: 650 !important;
}

p, label, span {
    color: #29332D;
}

/* Header */
.app-header {
    padding: 1.5rem 0 1.2rem 0;
    border-bottom: 1px solid #DCE4DD;
    margin-bottom: 1.8rem;
}

.app-label {
    color: #3F7058;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}

.app-description {
    color: #69756D;
    font-size: 0.98rem;
    line-height: 1.7;
    max-width: 700px;
}

/* Section */
.section-heading {
    font-size: 1.1rem;
    font-weight: 650;
    color: #244C3A;
    padding-bottom: 0.6rem;
    margin-top: 1rem;
    border-bottom: 1px solid #DCE4DD;
}

/* Input */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background-color: #FFFFFF;
    border: 1px solid #D5DED6;
    border-radius: 7px;
}

div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: #3F7058;
    box-shadow: 0 0 0 1px #3F7058;
}

/* Button */
.stFormSubmitButton button {
    background-color: #244C3A !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 7px !important;
    height: 3rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stFormSubmitButton button:hover {
    background-color: #3F7058 !important;
    border: none !important;
}

/* Result */
.result-container {
    background-color: #EAF0EB;
    border-left: 4px solid #3F7058;
    padding: 1.3rem 1.5rem;
    border-radius: 6px;
    margin: 1rem 0;
}

.result-label {
    color: #52685A;
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 0.4rem;
}

.result-value {
    color: #244C3A;
    font-size: 2.2rem;
    font-weight: 750;
}

.result-unit {
    color: #52685A;
    font-size: 0.95rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #EEF2ED;
    border-right: 1px solid #DCE4DD;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #244C3A !important;
}

/* Metric */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE4DD;
    padding: 0.9rem;
    border-radius: 7px;
}

/* Divider */
hr {
    border-color: #DCE4DD;
}

/* Footer */
.footer {
    color: #89938C;
    font-size: 0.78rem;
    text-align: center;
    margin-top: 3rem;
    padding-top: 1rem;
    border-top: 1px solid #DCE4DD;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD MODEL DAN METADATA
# ============================================================

@st.cache_resource
def muat_berkas():
    model = joblib.load("model_regresi.joblib")

    with open("metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    return model, meta


model, meta = muat_berkas()


def label(nama):
    return meta.get("label_kolom", {}).get(nama, nama)


# ============================================================
# HEADER
# ============================================================

st.markdown(f"""
<div class="app-header">
    <div class="app-label">CARDIOVASCULAR ANALYSIS</div>
    <h1>{meta["judul_aplikasi"]}</h1>
    <div class="app-description">
        Aplikasi ini digunakan untuk memperkirakan
        <b>{meta["label_target"]}</b> berdasarkan data
        karakteristik pengguna menggunakan model
        Regresi Linear.
        <br><br>
        Masukkan informasi sesuai kondisi Anda untuk
        mendapatkan hasil estimasi dari model.
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# FORM INPUT
# ============================================================

st.markdown(
    '<div class="section-heading">Data Pengguna</div>',
    unsafe_allow_html=True
)

st.caption(
    "Lengkapi seluruh informasi berikut sesuai dengan kondisi Anda."
)

with st.form("formulir_prediksi"):

    masukan = {}

    # Input numerik
    if meta["kolom_numerik"]:

        st.markdown("**Informasi numerik**")

        kolom = st.columns(2)

        for i, nama in enumerate(meta["kolom_numerik"]):

            batas = meta["rentang_numerik"][nama]

            with kolom[i % 2]:

                if batas.get("bulat"):

                    masukan[nama] = st.number_input(
                        label=label(nama),
                        min_value=int(batas["min"]),
                        max_value=int(batas["max"]),
                        value=int(batas["median"]),
                        step=1,
                        key=f"num_{nama}"
                    )

                else:

                    masukan[nama] = st.number_input(
                        label=label(nama),
                        min_value=float(batas["min"]),
                        max_value=float(batas["max"]),
                        value=float(batas["median"]),
                        step=0.1,
                        format="%.2f",
                        key=f"num_{nama}"
                    )

    # Input kategorik
    if meta["kolom_kategorik"]:

        st.markdown("---")
        st.markdown("**Informasi kategorik**")

        kolom = st.columns(2)

        for i, nama in enumerate(meta["kolom_kategorik"]):

            with kolom[i % 2]:

                masukan[nama] = st.selectbox(
                    label=label(nama),
                    options=meta["kategori_opsi"][nama],
                    key=f"cat_{nama}"
                )

    st.markdown("---")

    tombol = st.form_submit_button(
        "Hitung Prediksi",
        use_container_width=True
    )


# ============================================================
# PROSES PREDIKSI
# ============================================================

if tombol:

    urutan = (
        meta["kolom_numerik"]
        + meta["kolom_kategorik"]
    )

    baris = pd.DataFrame([masukan])[urutan]

    hasil = float(model.predict(baris)[0])

    mae = meta["metrik_uji"]["mae"]

    st.markdown("---")
    st.markdown("### Hasil Prediksi")

    if hasil < 0:

        st.warning(
            f"Model menghasilkan nilai negatif "
            f"({hasil:,.2f} {meta['satuan_target']}). "
            "Regresi Linear tidak memiliki batas bawah. "
            "Kombinasi masukan tertentu dapat menghasilkan "
            "nilai di luar rentang yang masuk akal."
        )

    else:

        st.markdown(f"""
        <div class="result-container">
            <div class="result-label">
                ESTIMASI {meta["label_target"].upper()}
            </div>
            <div class="result-value">
                {hasil:,.2f}
                <span class="result-unit">
                    {meta["satuan_target"]}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.caption(
        f"MAE model pada data uji: ±{mae:,.2f} "
        f"{meta['satuan_target']}. "
        "Hasil merupakan estimasi model, bukan kepastian."
    )

    with st.expander("Lihat data masukan"):

        st.dataframe(
            baris,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# SIDEBAR - INFORMASI MODEL
# ============================================================

with st.sidebar:

    st.markdown("## Informasi Model")

    st.caption(
        "Informasi performa model berdasarkan evaluasi data uji."
    )

    st.divider()

    st.metric(
        "R² Score",
        f"{meta['metrik_uji']['r2']:.4f}"
    )

    st.metric(
        "Mean Absolute Error",
        f"{meta['metrik_uji']['mae']:,.2f}"
    )

    st.metric(
        "Root Mean Squared Error",
        f"{meta['metrik_uji']['rmse']:,.2f}"
    )

    st.divider()

    st.markdown("**Detail Pelatihan**")

    st.caption(f"Tanggal pelatihan: {meta['tanggal_latih']}")

    st.caption(f"Library: scikit-learn {meta['versi_sklearn']}")

    st.markdown("**Sumber Dataset**")

    st.markdown(
        f"[Lihat dataset di Kaggle]({meta['sumber_dataset']})"
    )

    st.divider()

    st.caption(
        "Model dikembangkan untuk keperluan "
        "pembelajaran dan penelitian."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    Cardiovascular Prediction System
    <br>
    Machine Learning Project | Kelompok 6
</div>
""", unsafe_allow_html=True)
