# ============================================================
# VIU SENTIMENT DASHBOARD
# Dashboard Analisis Sentimen dan Prediksi Teks Multilingual
# ============================================================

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


# ============================================================
# 1. KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="VIU Sentiment Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(
        135deg,
        #100D1C,
        #171126,
        #21143A
    );
    color: #F5F1FF;
}

[data-testid="stSidebar"] {
    background-color: #100C1B;
    border-right: 1px solid #302344;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #D8C9EA;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -1px;
}

.subtitle {
    color: #B9A9CE;
    font-size: 14px;
}

.hero {
    background: linear-gradient(
        110deg,
        #6C35A8,
        #32145E
    );
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #8050B7;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 30px;
    font-weight: 800;
    color: #FFFFFF;
}

.hero-description {
    color: #E7D9F7;
    font-size: 14px;
}

.section-heading {
    font-size: 22px;
    font-weight: 700;
    color: #FFFFFF;
    margin-top: 25px;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background: #211832;
    border: 1px solid #3C2B54;
    border-radius: 14px;
    padding: 18px;
}

div[data-testid="stMetricLabel"] {
    color: #B9A9CE;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

.stButton > button {
    background: linear-gradient(
        100deg,
        #7540B5,
        #51238A
    );
    color: white;
    border: none;
    border-radius: 9px;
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

.stTextInput input {
    background: #211832;
    color: white;
    border: 1px solid #594174;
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


# ============================================================
# 3. PENGATURAN STOPWORD
# ============================================================

factory = StopWordRemoverFactory()
stop_words = set(factory.get_stop_words())

stop_words.update([
    "yg", "yang", "ga", "gak", "nggak",
    "aja", "sih", "nih", "nya", "deh",
    "dong", "kok", "banget", "sangat",
    "film", "viu"
])


# ============================================================
# 4. FUNGSI MEMBERSIHKAN KOMENTAR
# ============================================================

def bersihkan_teks(teks):

    if pd.isna(teks):
        return ""

    teks = str(teks).lower()

    teks = re.sub(r"http\S+|www\S+", " ", teks)

    teks = re.sub(r"[^\w\s]", " ", teks)

    kata = teks.split()

    kata_bersih = [
        k for k in kata
        if k not in stop_words and len(k) > 2
    ]

    return " ".join(kata_bersih)


# ============================================================
# 5. FUNGSI MEMPROSES DATA EXCEL
# ============================================================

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


# ============================================================
# 6. MODEL SENTIMEN MULTILINGUAL
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model():

    device = 0 if torch.cuda.is_available() else -1

    model = pipeline(
        "text-classification",
        model="Horizon-Labs/multilingual-sentiment-base",
        device=device
    )

    return model


# ============================================================
# 7. FUNGSI PREDIKSI SENTIMEN
# ============================================================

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
        raise ValueError(
            "Model tidak menghasilkan skor prediksi."
        )

    persen_positif = positif / total * 100
    persen_negatif = negatif / total * 100

    kesimpulan = (
        "Positif"
        if persen_positif >= persen_negatif
        else "Negatif"
    )

    # Perbandingan skor mentah model
    total_semua = positif + negatif + netral

    netral_lebih_dominan = (
        netral > max(positif, negatif)
    )

    return {
        "positif": persen_positif,
        "negatif": persen_negatif,
        "netral_asli": netral,
        "total_semua": total_semua,
        "kesimpulan": kesimpulan,
        "netral_dominan": netral_lebih_dominan
    }


# ============================================================
# 8. SIDEBAR DAN NAVIGASI
# ============================================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 10px 5px 20px 5px;">
        <div style="
            font-size: 25px;
            font-weight: 800;
            color: white;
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

    st.divider()

    menu = st.radio(
        "MENU NAVIGASI",
        [
            "Dashboard",
            "Data Komentar",
            "Visualisasi Sentimen",
            "Uji Sentimen Teks"
        ]
    )

    st.divider()

    st.caption("VIU SENTIMENT ANALYSIS")
    st.caption("Multilingual Text Classification")


# ============================================================
# 9. HEADER WEBSITE
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-title">
        VIU Sentiment Dashboard
    </div>
    <div class="hero-description">
        Platform analisis sentimen komentar pengguna Viu
        dengan visualisasi data dan prediksi teks multilingual.
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 10. UPLOAD FILE EXCEL
# ============================================================

with st.sidebar:

    st.markdown("### Dataset")

    file_excel = st.file_uploader(
        "Unggah file Excel",
        type=["xlsx", "xls"],
        key="upload_excel"
    )

    if file_excel is not None:

        try:

            data_baru = proses_data(file_excel)

            st.session_state["data_viu"] = data_baru

            st.success("Dataset berhasil dimuat.")

        except Exception as e:

            st.error(f"Gagal membaca file: {e}")


# ============================================================
# 11. MEMANGGIL DATA
# ============================================================

df = st.session_state.get("data_viu", None)


# ============================================================
# 12. TAMPILAN JIKA DATA BELUM TERSEDIA
# ============================================================

if df is None:

    st.title("Selamat Datang di VIU Analytics")

    st.write(
        "Silakan unggah file Excel hasil scraping Viu "
        "melalui bagian Dataset pada sidebar."
    )

    st.info(
        "File Excel harus memiliki kolom "
        "nama_pengguna, komentar, dan rating."
    )

    st.stop()


# ============================================================
# 13. MENGHITUNG SENTIMEN
# ============================================================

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

jumlah_tidak_diketahui = (
    jumlah_total - jumlah_diketahui
)

persen_positif = (
    jumlah_positif / jumlah_diketahui * 100
    if jumlah_diketahui > 0 else 0
)

persen_negatif = (
    jumlah_negatif / jumlah_diketahui * 100
    if jumlah_diketahui > 0 else 0
)


# ============================================================
# 14. HALAMAN DASHBOARD
# ============================================================

if menu == "Dashboard":

    st.markdown(
        '<div class="section-heading">Ringkasan Analisis</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Komentar",
        f"{jumlah_total:,}"
    )

    col2.metric(
        "Komentar Positif",
        f"{jumlah_positif:,}",
        f"{persen_positif:.2f}%"
    )

    col3.metric(
        "Komentar Negatif",
        f"{jumlah_negatif:,}",
        f"{persen_negatif:.2f}%"
    )

    col4.metric(
        "Tidak Diketahui",
        f"{jumlah_tidak_diketahui:,}"
    )

    st.markdown(
        '<div class="section-heading">Distribusi Sentimen</div>',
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
            textprops={"color": "white"},
            wedgeprops={"width": 0.42}
        )

        ax.set_title(
            "Persentase Sentimen Komentar Viu",
            color="white",
            fontsize=14
        )

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info(
            "Belum tersedia komentar dengan rating 1 atau 5."
        )

    st.markdown(
        '<div class="section-heading">Informasi Dataset</div>',
        unsafe_allow_html=True
    )

    st.write(
        f"Jumlah data komentar yang dianalisis: **{jumlah_total:,}**"
    )

    st.write(
        "Rating 1 dikategorikan sebagai Negatif, "
        "sedangkan rating 5 dikategorikan sebagai Positif."
    )


# ============================================================
# 15. HALAMAN DATA KOMENTAR
# ============================================================

elif menu == "Data Komentar":

    st.markdown(
        '<div class="section-heading">Data Komentar Pengguna</div>',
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
            .str.contains(
                pencarian,
                case=False,
                na=False
            )
            |
            data_tampil["komentar"]
            .astype(str)
            .str.contains(
                pencarian,
                case=False,
                na=False
            )
        )

        data_tampil = data_tampil[mask]

    filter_sentimen = st.selectbox(
        "Filter berdasarkan sentimen",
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
        f"Jumlah data yang ditampilkan: {len(data_tampil):,}"
    )

    output_excel = io.BytesIO()

    with pd.ExcelWriter(
        output_excel,
        engine="openpyxl"
    ) as writer:

        data_tampil.to_excel(
            writer,
            sheet_name="Data Komentar",
            index=False
        )

    output_excel.seek(0)

    st.download_button(
        label="Unduh Data Excel",
        data=output_excel,
        file_name="Data_Komentar_VIU.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


# ============================================================
# 16. HALAMAN VISUALISASI SENTIMEN
# ============================================================

elif menu == "Visualisasi Sentimen":

    st.markdown(
        '<div class="section-heading">Visualisasi Sentimen</div>',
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

        st.info(
            "Belum tersedia data sentimen untuk divisualisasikan."
        )

    # WORD CLOUD

    st.markdown(
        '<div class="section-heading">Word Cloud</div>',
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

        ax.imshow(
            wordcloud,
            interpolation="bilinear"
        )

        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info(
            "Tidak ada kata yang dapat ditampilkan."
        )

    # FREKUENSI KATA

    st.markdown(
        '<div class="section-heading">15 Kata Paling Sering Muncul</div>',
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

        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            df_kata,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Belum tersedia frekuensi kata."
        )


# ============================================================
# 17. HALAMAN UJI SENTIMEN TEKS BEBAS
# ============================================================

elif menu == "Uji Sentimen Teks":

    st.markdown(
        '<div class="section-heading">Uji Sentimen Teks Bebas</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Masukkan kalimat atau komentar untuk mengetahui "
        "kecenderungan sentimennya."
    )

    st.caption(
        "Gunakan bahasa yang didukung oleh model multilingual."
    )

    teks_input = st.text_area(
        "Masukkan kalimat yang ingin dianalisis",
        placeholder="Contoh: Film ini memiliki cerita yang sangat menarik.",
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
                    "Model sedang menganalisis teks..."
                ):

                    hasil_prediksi = prediksi_sentimen(
                        teks_input.strip()
                    )

                st.markdown(
                    '<div class="section-heading">Hasil Analisis</div>',
                    unsafe_allow_html=True
                )

                st.markdown("**Kalimat yang dianalisis:**")

                st.info(teks_input)

                col1, col2 = st.columns(2)

                col1.metric(
                    "Sentimen Positif",
                    f"{hasil_prediksi['positif']:.2f}%"
                )

                col2.metric(
                    "Sentimen Negatif",
                    f"{hasil_prediksi['negatif']:.2f}%"
                )

                st.markdown(
                    '<div class="section-heading">Kesimpulan</div>',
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

                if hasil_prediksi["netral_dominan"]:

                    st.warning(
                        "Model mendeteksi kecenderungan netral. "
                        "Karena fitur ini hanya menampilkan dua kategori, "
                        "hasil tetap ditampilkan sebagai Positif atau Negatif."
                    )

                st.caption(
                    "Persentase merupakan normalisasi skor positif "
                    "dan negatif. Nilai tersebut bukan probabilitas "
                    "mentah model."
                )

            except Exception as e:

                st.error(
                    f"Terjadi kesalahan saat analisis: {e}"
                )


# ============================================================
# 18. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align: center;
        color: #8F7DA7;
        font-size: 12px;
        padding: 15px 0;">
        VIU SENTIMENT DASHBOARD<br>
        Sentiment Analysis and Multilingual Text Classification
    </div>
    """,
    unsafe_allow_html=True
)
