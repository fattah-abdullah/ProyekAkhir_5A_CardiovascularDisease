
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
# COLOR PALETTE: MEDICAL BLUE + FRESH TEAL
# ============================================================

st.markdown("""
<style>

/* ================= GENERAL ================= */

.stApp {
    background-color: #F4F8FB;
    color: #263746;
}

.block-container {
    max-width: 1050px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* ================= TYPOGRAPHY ================= */

h1, h2, h3 {
    color: #174A70 !important;
    font-weight: 650 !important;
}

p, label {
    color: #344B5E;
}

/* ================= HEADER ================= */

.app-header {
    background-color: #FFFFFF;
    padding: 2rem;
    border: 1px solid #E0EAF1;
    border-radius: 12px;
    margin-bottom: 2rem;
    border-top: 4px solid #238B91;
}

.app-label {
    color: #238B91;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 0.7rem;
}

.app-title {
    color: #174A70;
    font-size: 2rem;
    font-weight: 750;
    line-height: 1.3;
    margin-bottom: 0.7rem;
}

.app-description {
    color: #64798A;
    font-size: 0.97rem;
    line-height: 1.8;
}

/* ================= SECTION ================= */

.section-heading {
    color: #174A70;
    font-size: 1.12rem;
    font-weight: 700;
    padding-bottom: 0.7rem;
    margin-top: 1rem;
    margin-bottom: 0.7rem;
    border-bottom: 1px solid #DCE7EF;
}

/* ================= INPUT ================= */

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background-color: #FFFFFF;
    border: 1px solid #D5E1EA;
    border-radius: 7px;
}

div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: #238B91;
    box-shadow: 0 0 0 1px #238B91;
}

/* Input labels */
.stNumberInput label,
.stSelectbox label {
    color: #344B5E !important;
    font-weight: 550 !important;
}

/* ================= BUTTON ================= */

.stFormSubmitButton button {
    background-color: #176B87 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 7px !important;
    height: 3rem;
    font-weight: 650;
    transition: 0.2s ease;
}

.stFormSubmitButton button:hover {
    background-color: #238B91 !important;
    color: #FFFFFF !important;
}

/* ================= RESULT ================= */

.result-container {
    background-color: #E7F4F3;
    border: 1px solid #C8E5E2;
    border-left: 5px solid #238B91;
    padding: 1.5rem;
    border-radius: 9px;
    margin: 1rem 0;
}

.result-label {
    color: #397B7D;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.8px;
    margin-bottom: 0.5rem;
}

.result-value {
    color: #176B70;
    font-size: 2.4rem;
    font-weight: 750;
    line-height: 1.3;
}

.result-unit {
    color: #397B7D;
    font-size: 1rem;
    font-weight: 500;
}

/* ================= SIDEBAR ================= */

section[data-testid="stSidebar"] {
    background-color: #EAF2F7;
    border-right: 1px solid #DCE7EF;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #174A70 !important;
}

/* ================= METRIC ================= */

div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE7EF;
    padding: 1rem;
    border-radius: 8px;
}

div[data-testid="stMetricLabel"] {
    color: #64798A !important;
}

div[data-testid="stMetricValue"] {
    color: #176B87 !important;
}

/* ================= EXPANDER ================= */

div[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #DCE7EF;
    border-radius: 8px;
}

/* ================= DIVIDER ================= */

hr {
    border-color: #DCE7EF;
}

/* ================= FOOTER ================= */

.footer {
    color: #8496A5;
    font-size: 0.8rem;
    text-align: center;
    margin-top: 3rem;
    padding-top: 1.2rem;
    border-top: 1px solid #DCE7EF;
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

    <div class="app-title">
        {meta["judul_aplikasi"]}
    </div>

    <div class="app-description">
        Aplikasi prediksi <b>{meta["label_target"]}</b>
        menggunakan model Machine Learning dengan metode
        Regresi Linear.

        <br><br>

        Silakan masukkan informasi sesuai kondisi Anda
        untuk memperoleh hasil estimasi berdasarkan
        model yang telah dilatih.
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
    "Lengkapi informasi berikut untuk melakukan prediksi."
)

with st.form("formulir_prediksi"):

    masukan = {}

    # ---------------- NUMERIK ----------------

    if meta["kolom_numerik"]:

        st.markdown("**Informasi Numerik**")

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

    # ---------------- KATEGORIK ----------------

    if meta["kolom_kategorik"]:

        st.markdown("---")
        st.markdown("**Informasi Kategorik**")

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
            "Regresi Linear tidak memiliki batas bawah, "
            "sehingga kombinasi masukan tertentu dapat "
            "menghasilkan nilai di luar rentang yang masuk akal. "
            "Hasil ini perlu ditinjau lebih lanjut."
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
        f"Rata-rata kesalahan model pada data uji adalah "
        f"±{mae:,.2f} {meta['satuan_target']} (MAE). "
        "Hasil merupakan estimasi model, bukan kepastian."
    )

    with st.expander("Lihat data yang dikirim ke model"):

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
        "Evaluasi performa model berdasarkan data pengujian."
    )

    st.divider()

    st.metric(
        label="R² Score",
        value=f"{meta['metrik_uji']['r2']:.4f}"
    )

    st.metric(
        label="Mean Absolute Error (MAE)",
        value=f"{meta['metrik_uji']['mae']:,.2f}"
    )

    st.metric(
        label="Root Mean Squared Error (RMSE)",
        value=f"{meta['metrik_uji']['rmse']:,.2f}"
    )

    st.divider()

    st.markdown("**Detail Pelatihan**")

    st.caption(
        f"Tanggal pelatihan: {meta['tanggal_latih']}"
    )

    st.caption(
        f"Library: scikit-learn {meta['versi_sklearn']}"
    )

    st.divider()

    st.markdown("**Sumber Dataset**")

    st.markdown(
        f"[Lihat Dataset di Kaggle]({meta['sumber_dataset']})"
    )

    st.divider()

    st.caption(
        "Aplikasi ini dikembangkan untuk keperluan "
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
