import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
import io
import torch

from collections import Counter
from wordcloud import WordCloud
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory
)
from transformers import pipeline


# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="VIU Sentiment Dashboard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. DESAIN WEBSITE
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(
        135deg,
        #100D1C 0%,
        #171126 55%,
        #21143A 100%
    );
    color: #F5F1FF;
}

[data-testid="stSidebar"] {
    background: #100C1B;
    border-right: 1px solid #302344;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -1px;
}

.subtitle {
    color: #B7A9CD;
    font-size: 14px;
    margin-bottom: 25px;
}

.hero {
    background: linear-gradient(
        120deg,
        #6C35A8,
        #32145E
    );
    padding: 32px;
    border-radius: 18px;
    margin-bottom: 25px;
    border: 1px solid #8050B7;
}

.hero h1 {
    color: white;
    font-size: 30px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #E7D9F7;
    font-size: 14px;
}

.metric-card {
    background: #211832;
    border: 1px solid #3C2B54;
    border-radius: 15px;
    padding: 22px;
    min-height: 125px;
}

.metric-label {
    color: #B9A9CE;
    font-size: 13px;
    font-weight: 500;
}

.metric-value {
    color: white;
    font-size: 29px;
    font-weight: 800;
    margin-top: 10px;
}

.metric-positive {
    color: #65D6A0;
}

.metric-negative {
    color: #FF7D91;
}

.section-title {
    color: #FFFFFF;
    font-size: 21px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background: #211832;
    border: 1px solid #3C2B54;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #B9A9CE;
}

div[data-testid="stMetricValue"] {
    color: white;
}

.stButton > button {
    background: linear-gradient(
        100deg,
        #7540B5,
        #51238A
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 600;
    min-height: 43px;
}

.stButton > button:hover {
    background: #8953C8;
    color: white;
    border: none;
}

.stTextArea textarea {
    background: #211832;
    color: white;
    border: 1px solid #594174;
    border-radius: 10px;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: #211832;
    border-color: #594174;
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid #3C2B54;
    border-radius: 10px;
}

hr {
    border-color: #3C2B54;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. FUNGSI PEMBERSIHAN KOMENTAR
# =====================================================

factory = StopWordRemoverFactory()
stop_words = set(factory.get_stop_words())

stop_words.update([
    "yg", "yang", "ga", "gak", "nggak",
    "aja", "sih", "nih", "nya", "deh",
    "dong", "kok", "banget", "sangat",
    "film", "viu"
])


def bersihkan_teks(teks):

    if pd.isna(teks):
        return ""

    teks = str(teks).lower()

    teks = re.sub(r"http\S+|www\S+", " ", teks)
    teks = re.sub(r"[^a-zA-ZÀ-ÿ\s]", " ", teks)

    kata = teks.split()

    kata_bersih = [
        k for k in kata
        if k not in stop_words and len(k) > 2
    ]

    return " ".join(kata_bersih)


# =====================================================
# 4. PROSES DATA EXCEL
# =====================================================

def proses_data(file):

    data = pd.read_excel(file)

    kolom_wajib = [
        "nama_pengguna",
        "komentar",
        "rating"
    ]

    for kolom in kolom_wajib:
        if kolom not in data.columns:
            raise ValueError(
                f"Kolom '{kolom}' tidak ditemukan dalam Excel."
            )

    data["rating"] = pd.to_numeric(
        data["rating"],
        errors="coerce"
    )

    def klasifikasi(rating):

        if rating == 1:
            return "Negatif"

        elif rating == 5:
            return "Positif"

        return "Tidak Diketahui"

    data["sentimen"] = data["rating"].apply(klasifikasi)

    data["komentar_bersih"] = data["komentar"].apply(
        bersihkan_teks
    )

    return data


# =====================================================
# 5. MODEL PREDIKSI MULTILINGUAL
# =====================================================

@st.cache_resource(show_spinner="Memuat model analisis sentimen...")
def load_model():

    device = 0 if torch.cuda.is_available() else -1

    model = pipeline(
        "text-classification",
        model="Horizon-Labs/multilingual-sentiment-base",
        device=device
    )

    return model


def prediksi_sentimen(teks):

    model = load_model()

    hasil = model(
        teks,
        top_k=None,
        truncation=True,
        max_length=512
    )

    if hasil and isinstance(hasil[0], list):
        hasil = hasil[0]

    skor = {
        item["label"].lower(): item["score"]
        for item in hasil
    }

    positif = skor.get("positive", 0)
    negatif = skor.get("negative", 0)
    netral = skor.get("neutral", 0)

    total = positif + negatif

    if total <= 0:
        raise ValueError("Model tidak menghasilkan skor sentimen.")

    persen_positif = positif / total * 100
    persen_negatif = negatif / total * 100

    kesimpulan = (
        "Positif"
        if persen_positif >= persen_negatif
        else "Negatif"
    )

    return {
        "positif": persen_positif,
        "negatif": persen_negatif,
        "netral_asli": netral,
        "kesimpulan": kesimpulan
    }


# =====================================================
# 6. SIDEBAR DAN NAVIGASI
# =====================================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 10px 5px 25px 5px;">
        <div style="
            font-size: 24px;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: 1px;">
            VIU ANALYTICS
        </div>
        <div style="
            font-size: 11px;
            color: #A996C2;
            margin-top: 5px;">
            SENTIMENT ANALYSIS PLATFORM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    menu = st.radio(
        "NAVIGASI",
        [
            "Dashboard",
            "Data Komentar",
            "Visualisasi Sentimen",
            "Uji Sentimen Teks"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.caption("VIU SENTIMENT ANALYSIS")
    st.caption("Multilingual Text Classification")


# =====================================================
# 7. HEADER UTAMA
# =====================================================

st.markdown("""
<div class="hero">
    <h1>VIU Sentiment Dashboard</h1>
    <p>
        Platform analisis sentimen komentar pengguna Viu
        dengan visualisasi data dan prediksi teks multilingual.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 8. UPLOAD DATA
# =====================================================

with st.sidebar:

    st.markdown("### Dataset")

    file_excel = st.file_uploader(
        "Unggah file Excel",
        type=["xlsx", "xls"]
    )

    if file_excel is not None:

        try:
            data_baru = proses_data(file_excel)
            st.session_state["data_viu"] = data_baru
            st.success("Dataset berhasil dimuat.")

        except Exception as e:
            st.error(f"Gagal membaca file: {e}")


# Mengambil data dari session
df = st.session_state.get("data_viu", None)


# =====================================================
# 9. HALAMAN JIKA DATA BELUM DIUNGGAH
# =====================================================

if df is None:

    st.markdown("""
    <div style="
        background: #211832;
        border: 1px solid #49345F;
        border-radius: 15px;
        padding: 35px;
        text-align: center;
        margin-top: 20px;">
        <h2 style="color: white;">
            Selamat Datang di VIU Analytics
        </h2>
        <p style="color: #B9A9CE;">
            Silakan unggah file Excel hasil scraping Viu
            melalui panel Dataset di sebelah kiri.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.stop()


# =====================================================
# 10. DATA SENTIMEN
# =====================================================

df_terklasifikasi = df[
    df["sentimen"].isin(["Positif", "Negatif"])
]

jumlah_total = len(df)

jumlah_positif = (
    df_terklasifikasi["sentimen"] == "Positif"
).sum()

jumlah_negatif = (
    df_terklasifikasi["sentimen"] == "Negatif"
).sum()

jumlah_diketahui = len(df_terklasifikasi)

persen_positif = (
    jumlah_positif / jumlah_diketahui * 100
    if jumlah_diketahui else 0
)

persen_negatif = (
    jumlah_negatif / jumlah_diketahui * 100
    if jumlah_diketahui else 0
)


# =====================================================
# 11. HALAMAN DASHBOARD
# =====================================================

if menu == "Dashboard":

    st.markdown(
        '<div class="section-title">Ringkasan Analisis</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Komentar",
            f"{jumlah_total:,}"
        )

    with col2:
        st.metric(
            "Komentar Positif",
            f"{jumlah_positif:,}",
            f"{persen_positif:.2f}%"
        )

    with col3:
        st.metric(
            "Komentar Negatif",
            f"{jumlah_negatif:,}",
            f"{persen_negatif:.2f}%"
        )

    with col4:
        st.metric(
            "Tidak Diketahui",
            f"{jumlah_total - jumlah_diketahui:,}"
        )

    st.markdown(
        '<div class="section-title">Distribusi Sentimen</div>',
        unsafe_allow_html=True
    )

    if jumlah_diketahui > 0:

        fig, ax = plt.subplots(figsize=(8, 4))

        fig.patch.set_facecolor("#211832")
        ax.set_facecolor("#211832")

        ax.pie(
            [jumlah_positif, jumlah_negatif],
            labels=["Positif", "Negatif"],
            autopct="%1.1f%%",
            startangle=90,
            colors=["#65D6A0", "#FF7D91"],
            textprops={"color": "white", "fontsize": 11},
            wedgeprops={"width": 0.42}
        )

        ax.set_title(
            "Persentase Sentimen Komentar Viu",
            color="white",
            fontsize=14,
            pad=20
        )

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Belum ada komentar dengan rating 1 atau 5.")

    st.markdown(
        '<div class="section-title">Informasi Dataset</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Dataset berisi",
        f"**{jumlah_total:,} komentar**",
        "hasil scraping aplikasi Viu."
    )

    st.caption(
        "Klasifikasi berdasarkan rating: 1 = Negatif dan 5 = Positif."
    )


# =====================================================
# 12. HALAMAN DATA KOMENTAR
# =====================================================

elif menu == "Data Komentar":

    st.markdown(
        '<div class="section-title">Data Komentar Pengguna</div>',
        unsafe_allow_html=True
    )

    pencarian = st.text_input(
        "Cari nama pengguna atau komentar"
    )

    data_tampil = df.copy()

    if pencarian:

        mask = (
            data_tampil["nama_pengguna"]
            .astype(str)
            .str.contains(pencarian, case=False, na=False)
            |
            data_tampil["komentar"]
            .astype(str)
            .str.contains(pencarian, case=False, na=False)
        )

        data_tampil = data_tampil[mask]

    filter_sentimen = st.selectbox(
        "Filter sentimen",
        [
            "Semua",
            "Positif",
            "Negatif",
            "Tidak Diketahui"
        ]
    )

    if filter_sentimen != "Semua":

        data_tampil = data_tampil[
            data_tampil["sentimen"] == filter_sentimen
        ]

    kolom_tampil = [
        kolom for kolom in [
            "nama_pengguna",
            "komentar",
            "rating",
            "tanggal",
            "jumlah_like",
            "sentimen"
        ]
        if kolom in data_tampil.columns
    ]

    st.dataframe(
        data_tampil[kolom_tampil],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Menampilkan {len(data_tampil):,} data komentar."
    )

    hasil_excel = io.BytesIO()

    with pd.ExcelWriter(
        hasil_excel,
        engine="openpyxl"
    ) as writer:

        data_tampil.to_excel(
            writer,
            sheet_name="Data Komentar",
            index=False
        )

    st.download_button(
        "Unduh Data Excel",
        data=hasil_excel.getvalue(),
        file_name="Data_Komentar_VIU.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


# =====================================================
# 13. HALAMAN VISUALISASI SENTIMEN
# =====================================================

elif menu == "Visualisasi Sentimen":

    st.markdown(
        '<div class="section-title">Visualisasi Sentimen</div>',
        unsafe_allow_html=True
    )

    if jumlah_diketahui > 0:

        col1, col2 = st.columns(2)

        with col1:

            fig, ax = plt.subplots(figsize=(6, 4))

            fig.patch.set_facecolor("#211832")
            ax.set_facecolor("#211832")

            ax.bar(
                ["Positif", "Negatif"],
                [jumlah_positif, jumlah_negatif],
                color=["#65D6A0", "#FF7D91"],
                width=0.5
            )

            ax.set_title(
                "Jumlah Sentimen",
                color="white"
            )

            ax.tick_params(colors="white")
            ax.spines["bottom"].set_color("#594174")
            ax.spines["left"].set_color("#594174")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            st.pyplot(fig)
            plt.close(fig)

        with col2:

            fig, ax = plt.subplots(figsize=(6, 4))

            fig.patch.set_facecolor("#211832")
            ax.set_facecolor("#211832")

            ax.pie(
                [jumlah_positif, jumlah_negatif],
                labels=["Positif", "Negatif"],
                autopct="%1.1f%%",
                colors=["#65D6A0", "#FF7D91"],
                textprops={"color": "white"}
            )

            ax.set_title(
                "Persentase Sentimen",
                color="white"
            )

            st.pyplot(fig)
            plt.close(fig)

    else:
        st.info("Belum tersedia data sentimen untuk divisualisasikan.")

    st.markdown(
        '<div class="section-title">Word Cloud</div>',
        unsafe_allow_html=True
    )

    seluruh_komentar = " ".join(
        df["komentar_bersih"].dropna().astype(str)
    )

    if seluruh_komentar.strip():

        wordcloud = WordCloud(
            width=1200,
            height=550,
            background_color="#211832",
            colormap="plasma",
            max_words=100,
            collocations=False
        ).generate(seluruh_komentar)

        fig, ax = plt.subplots(figsize=(14, 6))

        fig.patch.set_facecolor("#211832")
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Tidak ada kata yang dapat ditampilkan.")

    st.markdown(
        '<div class="section-title">15 Kata Paling Sering Muncul</div>',
        unsafe_allow_html=True
    )

    daftar_kata = seluruh_komentar.split()
    frekuensi = Counter(daftar_kata).most_common(15)

    if frekuensi:

        df_kata = pd.DataFrame(
            frekuensi,
            columns=["Kata", "Frekuensi"]
        )

        fig, ax = plt.subplots(figsize=(10, 6))

        fig.patch.set_facecolor("#211832")
        ax.set_facecolor("#211832")

        ax.barh(
            df_kata["Kata"][::-1],
            df_kata["Frekuensi"][::-1],
            color="#9563C7"
        )

        ax.set_title(
            "Frekuensi Kata",
            color="white"
        )

        ax.tick_params(colors="white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#594174")
        ax.spines["left"].set_color("#594174")

        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            df_kata,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Belum tersedia frekuensi kata.")


# =====================================================
# 14. HALAMAN UJI SENTIMEN TEKS BEBAS
# =====================================================

elif menu == "Uji Sentimen Teks":

    st.markdown(
        '<div class="section-title">Uji Sentimen Teks Bebas</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style="
        background: #211832;
        border: 1px solid #49345F;
        border-radius: 15px;
        padding: 23px;
        margin-bottom: 20px;">

        <h3 style="color: white; margin-top: 0;">
            Analisis Sentimen Multilingual
        </h3>

        <p style="color: #B9A9CE;">
            Masukkan komentar atau kalimat dalam bahasa
            yang didukung model. Sistem akan menganalisis
            kecenderungan sentimen teks tersebut.
        </p>
    </div>
    """, unsafe_allow_html=True)

    teks_input = st.text_area(
        "Masukkan kalimat yang ingin dianalisis",
        placeholder="Contoh: The story is amazing and the acting is excellent.",
        height=150
    )

    if st.button(
        "Analisis Sentimen",
        use_container_width=True
    ):

        if not teks_input.strip():

            st.warning(
                "Silakan masukkan kalimat terlebih dahulu."
            )

        else:

            try:

                with st.spinner(
                    "Sedang menganalisis kalimat..."
                ):

                    hasil_prediksi = prediksi_sentimen(
                        teks_input.strip()
                    )

                st.markdown(
                    '<div class="section-title">Hasil Analisis</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"""
                    <div style="
                        background: #211832;
                        border: 1px solid #49345F;
                        padding: 20px;
                        border-radius: 12px;
                        margin-bottom: 20px;">
                        <p style="color: #B9A9CE; font-size: 13px;">
                            Kalimat yang dianalisis
                        </p>
                        <p style="color: white; font-size: 16px;">
                            {teks_input}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Sentimen Positif",
                        f"{hasil_prediksi['positif']:.2f}%"
                    )

                with col2:

                    st.metric(
                        "Sentimen Negatif",
                        f"{hasil_prediksi['negatif']:.2f}%"
                    )

                st.markdown(
                    '<div class="section-title">Kesimpulan</div>',
                    unsafe_allow_html=True
                )

                if hasil_prediksi["kesimpulan"] == "Positif":

                    st.success(
                        "Hasil analisis menunjukkan kecenderungan POSITIF."
                    )

                else:

                    st.error(
                        "Hasil analisis menunjukkan kecenderungan NEGATIF."
                    )

                if hasil_prediksi["netral_asli"] > max(
                    hasil_prediksi["positif"],
                    hasil_prediksi["negatif"]
                ) * (
                    hasil_prediksi["positif"]
                    + hasil_prediksi["negatif"]
                ) / 100:

                    st.warning(
                        "Catatan: model menunjukkan kecenderungan netral. "
                        "Karena fitur ini hanya menampilkan dua kategori, "
                        "hasil tetap ditampilkan sebagai positif atau negatif."
                    )

                st.caption(
                    "Persentase positif dan negatif merupakan skor yang "
                    "dinormalisasi dari dua kategori tersebut, bukan "
                    "probabilitas mentah model."
                )

            except Exception as e:

                st.error(
                    f"Terjadi kesalahan saat melakukan prediksi: {e}"
                )


# =====================================================
# 15. FOOTER
# =====================================================

st.markdown("---")

st.markdown("""
<div style="
    text-align: center;
    padding: 15px;
    color: #8F7DA7;
    font-size: 12px;">

    VIU SENTIMENT DASHBOARD<br>
    Sentiment Analysis and Multilingual Text Classification

</div>
""", unsafe_allow_html=True)
