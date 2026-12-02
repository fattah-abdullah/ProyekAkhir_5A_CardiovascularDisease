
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
# COLOR PALETTE: OCEAN BLUE + FRESH TEAL
# ============================================================

st.markdown("""
<style>

/* GENERAL */
.stApp {
    background-color: #F4F9FC;
    color: #263746;
}

.block-container {
    max-width: 1050px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* TYPOGRAPHY */
h1, h2, h3 {
    color: #205781 !important;
    font-weight: 650 !important;
}

p, label, span {
    color: #344B5E;
}

/* HEADER */
.app-header {
    padding: 1.5rem 0 1.2rem 0;
    border-bottom: 1px solid #DCEAF1;
    margin-bottom: 1.8rem;
}

.app-label {
    color: #159A9C;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}

.app-description {
    color: #637C8D;
    font-size: 0.98rem;
    line-height: 1.7;
    max-width: 700px;
}

/* SECTION */
.section-heading {
    font-size: 1.1rem;
    font-weight: 650;
    color: #205781;
    padding-bottom: 0.6rem;
    margin-top: 1rem;
    border-bottom: 1px solid #DCEAF1;
}

/* INPUT */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background-color: #FFFFFF;
    border: 1px solid #D5E4EC;
    border-radius: 7px;
}

div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: #159A9C;
    box-shadow: 0 0 0 1px #159A9C;
}

/* BUTTON */
div[data-testid="stFormSubmitButton"] {
    width: 100%;
}

div[data-testid="stFormSubmitButton"] button {
    width: 100%;
    min-height: 3.2rem;
    height: 3.2rem;

    display: flex !important;
    align-items: center !important;
    justify-content: center !important;

    background-color: #159A9C !important;
    color: #FFFFFF !important;

    border: none !important;
    border-radius: 9px !important;

    padding: 0.75rem 1.5rem !important;

    font-size: 1rem !important;
    font-weight: 650 !important;

    transition: background-color 0.2s ease;
}

/* BUTTON TEXT */
div[data-testid="stFormSubmitButton"] button p {
    color: #FFFFFF !important;
    font-size: 1rem !important;
    font-weight: 650 !important;

    margin: 0 !important;
    padding: 0 !important;

    line-height: 1.2 !important;
    text-align: center !important;
}

/* BUTTON INNER ELEMENTS */
div[data-testid="stFormSubmitButton"] button * {
    color: #FFFFFF !important;
}

/* BUTTON HOVER */
div[data-testid="stFormSubmitButton"] button:hover {
    background-color: #117F83 !important;
    border: none !important;
    color: #FFFFFF !important;
}

/* BUTTON FOCUS */
div[data-testid="stFormSubmitButton"] button:focus {
    color: #FFFFFF !important;
    box-shadow: 0 0 0 3px #B8E4E2 !important;
}

/* BUTTON ACTIVE */
div[data-testid="stFormSubmitButton"] button:active {
    background-color: #0D6D72 !important;
    color: #FFFFFF !important;
}

/* RESULT */
.result-container {
    background-color: #E5F5F2;
    border-left: 4px solid #159A9C;
    padding: 1.3rem 1.5rem;
    border-radius: 6px;
    margin: 1rem 0;
}

.result-label {
    color: #397F7D;
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 0.4rem;
}

.result-value {
    color: #205781;
    font-size: 2.2rem;
    font-weight: 750;
}

.result-unit {
    color: #397F7D;
    font-size: 0.95rem;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background-color: #EAF3F8;
    border-right: 1px solid #DCEAF1;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #205781 !important;
}

/* METRIC */
div[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #DCEAF1;
    padding: 0.9rem;
    border-radius: 7px;
}

/* DIVIDER */
hr {
    border-color: #DCEAF1;
}

/* FOOTER */
.footer {
    color: #8499A8;
    font-size: 0.78rem;
    text-align: center;
    margin-top: 3rem;
    padding-top: 1rem;
    border-top: 1px solid #DCEAF1;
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

    # INPUT NUMERIK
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

    # INPUT KATEGORIK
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
