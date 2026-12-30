import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
from pathlib import Path
from collections import Counter
from io import BytesIO
from wordcloud import WordCloud
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from transformers import pipeline

# ============================================================
# 1. KONFIGURASI WEBSITE
# ============================================================

st.set_page_config(
    page_title="VIU Sentiment Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. DESAIN WEBSITE
# ============================================================

st.markdown("""
<style>
.stApp {
    background-color: #100d1c;
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background-color: #19132b;
}

.main-title {
    background: linear-gradient(120deg, #6c35a8, #32145e);
    padding: 30px;
    border-radius: 15px;
    margin-bottom: 25px;
}

.main-title h1 {
    color: white;
    margin-bottom: 5px;
}

.main-title p {
    color: #e5d9f5;
    margin-bottom: 0;
}

.metric-card {
    background: #211936;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #49316b;
    margin-bottom: 12px;
}

.metric-label {
    color: #c6b6df;
    font-size: 14px;
}

.metric-value {
    color: white;
    font-size: 28px;
    font-weight: bold;
}

div[data-testid="stMetric"] {
    background-color: #211936;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #49316b;
}

.stButton > button {
    background: linear-gradient(90deg, #7139ad, #4b237b);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton > button:hover {
    background: #8751c4;
    color: white;
}

h1, h2, h3 {
    color: #e2c8ff;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. PEMBERSIHAN TEKS
# ============================================================

factory = StopWordRemoverFactory()
stop_words = set(factory.get_stop_words())

stop_words.update([
    "yg", "aja", "sih", "nya", "nih", "deh",
    "dong", "banget", "kok", "ya",
    "the", "is", "are", "was", "were",
    "a", "an", "of", "to", "for", "with"
])


def bersihkan_teks(teks):
    teks = str(teks).lower()
    teks = re.sub(r"http\S+|www\S+", " ", teks)
    teks = re.sub(r"@\w+|#\w+", " ", teks)
    teks = re.sub(r"[^a-zA-Z\s]", " ", teks)
    teks = re.sub(r"\s+", " ", teks).strip()

    kata = [
        k for k in teks.split()
        if k not in stop_words and len(k) > 2
    ]

    return " ".join(kata)


# ============================================================
# 4. MEMPROSES DATASET EXCEL
# ============================================================

def proses_data(file_path):

    data = pd.read_excel(file_path)

    data.columns = data.columns.str.strip().str.lower()

    if "komentar" not in data.columns:
        raise ValueError("Kolom komentar tidak ditemukan.")

    if "rating" not in data.columns:
        raise ValueError("Kolom rating tidak ditemukan.")

    data = data.dropna(
        subset=["komentar", "rating"]
    ).copy()

    data["komentar"] = data["komentar"].astype(str)

    data["rating"] = pd.to_numeric(
        data["rating"],
        errors="coerce"
    )

    data = data.dropna(subset=["rating"]).copy()

    data["sentimen"] = data["rating"].apply(
        lambda x: "Positif" if x == 5
        else "Negatif" if x == 1
        else "Tidak Diketahui"
    )

    data["teks_bersih"] = data["komentar"].apply(
        bersihkan_teks
    )

    return data


# ============================================================
# 5. MEMUAT DATASET SECARA OTOMATIS
# ============================================================

@st.cache_data
def load_data_viu():

    file_path = Path(__file__).parent / "data_viu.xlsx"

    if not file_path.exists():
        raise FileNotFoundError(
            "File data_viu.xlsx tidak ditemukan."
        )

    return proses_data(file_path)


try:
    df = load_data_viu()

except Exception as e:
    st.error(f"Gagal memuat dataset: {e}")
    st.info(
        "Pastikan data_viu.xlsx berada dalam folder "
        "yang sama dengan app.py."
    )
    st.stop()


# ============================================================
# 6. PERHITUNGAN SENTIMEN
# ============================================================

total_data = len(df)

jumlah_positif = int(
    (df["sentimen"] == "Positif").sum()
)

jumlah_negatif = int(
    (df["sentimen"] == "Negatif").sum()
)

jumlah_tidak_diketahui = int(
    (df["sentimen"] == "Tidak Diketahui").sum()
)

total_diketahui = jumlah_positif + jumlah_negatif

if total_diketahui > 0:

    persen_positif = (
        jumlah_positif / total_diketahui
    ) * 100

    persen_negatif = (
        jumlah_negatif / total_diketahui
    ) * 100

else:
    persen_positif = 0
    persen_negatif = 0


# ============================================================
# 7. FUNGSI MEMBUAT FILE EXCEL
# ============================================================

def buat_excel(data):

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        data.to_excel(
            writer,
            index=False,
            sheet_name="Data Sentimen"
        )

    output.seek(0)

    return output.getvalue()


# ============================================================
# 8. MEMUAT MODEL MULTILINGUAL
# ============================================================

@st.cache_resource
def load_model():

    model = pipeline(
        "text-classification",
        model="Horizon-Labs/multilingual-sentiment-base",
        tokenizer="Horizon-Labs/multilingual-sentiment-base",
        device=-1
    )

    return model


# ============================================================
# 9. FUNGSI PREDIKSI SENTIMEN
# ============================================================

def prediksi_sentimen(teks):

    model = load_model()

    hasil = model(
        teks,
        truncation=True,
        max_length=512,
        top_k=None
    )

    if isinstance(hasil, list) and hasil:
        if isinstance(hasil[0], list):
            hasil = hasil[0]

    skor_positif = 0.0
    skor_negatif = 0.0
    skor_netral = 0.0

    for item in hasil:

        label = item["label"].lower()
        nilai = float(item["score"])

        if "positive" in label or "positif" in label:
            skor_positif = nilai

        elif "negative" in label or "negatif" in label:
            skor_negatif = nilai

        elif "neutral" in label or "netral" in label:
            skor_netral = nilai

    # Pastikan label model dapat dikenali
    if skor_positif == 0 and skor_negatif == 0:
        raise ValueError(
            "Label keluaran model tidak dikenali sebagai "
            "positif, negatif, atau netral."
        )

    total_dua_kelas = skor_positif + skor_negatif

    if total_dua_kelas > 0:

        persen_pos = (
            skor_positif / total_dua_kelas
        ) * 100

        persen_neg = (
            skor_negatif / total_dua_kelas
        ) * 100

    else:
        persen_pos = 0
        persen_neg = 0

    if skor_positif >= skor_negatif:
        prediksi = "Positif"
    else:
        prediksi = "Negatif"

    return (
        prediksi,
        persen_pos,
        persen_neg,
        skor_netral * 100
    )


# ============================================================
# 10. SIDEBAR MENU
# ============================================================

with st.sidebar:

    st.markdown("## VIU ANALYTICS")
    st.markdown("---")

    menu = st.radio(
        "MENU UTAMA",
        [
            "Dashboard",
            "Data Komentar",
            "Visualisasi Sentimen",
            "Uji Sentimen Teks"
        ]
    )

    st.markdown("---")

    st.markdown("### Informasi Dataset")

    st.success("Dataset berhasil dimuat otomatis.")

    st.metric(
        "Total Komentar",
        f"{total_data:,}"
    )

    st.caption("Sumber data: Komentar aplikasi Viu")


# ============================================================
# 11. HEADER WEBSITE
# ============================================================

st.markdown("""
<div class="main-title">
    <h1>Analisis Sentimen Aplikasi Viu</h1>
    <p>
        Dashboard analisis komentar pengguna aplikasi Viu
        berdasarkan kategori sentimen positif dan negatif.
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 12. MENU DASHBOARD
# ============================================================

if menu == "Dashboard":

    st.markdown("## Dashboard Analisis")

    st.write(
        "Berikut merupakan ringkasan hasil analisis "
        "sentimen komentar pengguna aplikasi Viu."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Komentar", f"{total_data:,}")

    with col2:
        st.metric("Sentimen Positif", f"{jumlah_positif:,}")

    with col3:
        st.metric("Sentimen Negatif", f"{jumlah_negatif:,}")

    with col4:
        st.metric(
            "Tidak Diketahui",
            f"{jumlah_tidak_diketahui:,}"
        )

    st.markdown("---")

    st.markdown("### Persentase Sentimen")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Sentimen Positif</div>
                <div class="metric-value">{persen_positif:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Sentimen Negatif</div>
                <div class="metric-value">{persen_negatif:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    if total_diketahui > 0:

        fig, ax = plt.subplots(figsize=(6, 4))

        fig.patch.set_facecolor("#211936")
        ax.set_facecolor("#211936")

        ax.pie(
            [jumlah_positif, jumlah_negatif],
            labels=["Positif", "Negatif"],
            autopct="%1.1f%%",
            startangle=90,
            colors=["#9b6bd3", "#e16b83"],
            textprops={"color": "white"},
            wedgeprops={"width": 0.4}
        )

        ax.set_title(
            "Distribusi Sentimen Pengguna Viu",
            color="white"
        )

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning("Belum ada data sentimen yang dapat dianalisis.")

    st.markdown("---")

    st.markdown("### Kesimpulan Analisis")

    if jumlah_positif > jumlah_negatif:
        st.success(
            "Komentar positif lebih banyak dibandingkan "
            "komentar negatif."
        )

    elif jumlah_negatif > jumlah_positif:
        st.warning(
            "Komentar negatif lebih banyak dibandingkan "
            "komentar positif."
        )

    else:
        st.info(
            "Jumlah komentar positif dan negatif sama."
        )


# ============================================================
# 13. MENU DATA KOMENTAR
# ============================================================

elif menu == "Data Komentar":

    st.markdown("## Data Komentar Pengguna Viu")

    st.write(
        "Halaman ini menampilkan dataset komentar "
        "yang digunakan dalam proses analisis sentimen."
    )

    kolom_tampil = [
        kolom for kolom in [
            "nama_pengguna",
            "komentar",
            "rating",
            "tanggal",
            "jumlah_like",
            "sentimen"
        ]
        if kolom in df.columns
    ]

    pencarian = st.text_input(
        "Cari komentar pengguna",
        placeholder="Masukkan kata yang ingin dicari..."
    )

    data_tampil = df.copy()

    if pencarian:

        data_tampil = data_tampil[
            data_tampil["komentar"].str.contains(
                pencarian,
                case=False,
                na=False
            )
        ]

    filter_sentimen = st.selectbox(
        "Filter Sentimen",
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

    st.write(
        f"Jumlah data ditampilkan: {len(data_tampil):,}"
    )

    st.dataframe(
        data_tampil[kolom_tampil],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Download Data Hasil Filter",
        data=buat_excel(data_tampil),
        file_name="data_komentar_viu.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


# ============================================================
# 14. MENU VISUALISASI SENTIMEN
# ============================================================

elif menu == "Visualisasi Sentimen":

    st.markdown("## Visualisasi Hasil Analisis")

    st.write(
        "Visualisasi digunakan untuk melihat distribusi "
        "sentimen dan kata-kata yang sering muncul."
    )

    tab1, tab2, tab3 = st.tabs([
        "Grafik Sentimen",
        "Word Cloud",
        "Frekuensi Kata"
    ])

    # --------------------------------------------------------
    # TAB 1: GRAFIK SENTIMEN
    # --------------------------------------------------------

    with tab1:

        st.markdown("### Perbandingan Sentimen")

        if total_diketahui > 0:

            sentimen_df = pd.DataFrame({
                "Sentimen": ["Positif", "Negatif"],
                "Jumlah": [
                    jumlah_positif,
                    jumlah_negatif
                ]
            })

            fig, ax = plt.subplots(figsize=(8, 5))

            fig.patch.set_facecolor("#211936")
            ax.set_facecolor("#211936")

            bars = ax.bar(
                sentimen_df["Sentimen"],
                sentimen_df["Jumlah"],
                color=["#9b6bd3", "#e16b83"]
            )

            ax.set_title(
                "Jumlah Komentar Berdasarkan Sentimen",
                color="white"
            )

            ax.set_ylabel("Jumlah Komentar", color="white")
            ax.tick_params(colors="white")

            for bar in bars:

                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{int(bar.get_height())}",
                    ha="center",
                    va="bottom",
                    color="white"
                )

            st.pyplot(fig)
            plt.close(fig)

            st.markdown("### Diagram Persentase Sentimen")

            fig, ax = plt.subplots(figsize=(6, 5))

            fig.patch.set_facecolor("#211936")
            ax.set_facecolor("#211936")

            ax.pie(
                [jumlah_positif, jumlah_negatif],
                labels=["Positif", "Negatif"],
                autopct="%1.2f%%",
                startangle=90,
                colors=["#9b6bd3", "#e16b83"],
                textprops={"color": "white"}
            )

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.warning("Belum ada data sentimen yang dapat divisualisasikan.")

    # --------------------------------------------------------
    # TAB 2: WORD CLOUD
    # --------------------------------------------------------

    with tab2:

        st.markdown("### Word Cloud Komentar Viu")

        teks_gabungan = " ".join(
            df["teks_bersih"].dropna().astype(str)
        )

        if teks_gabungan.strip():

            wordcloud = WordCloud(
                width=1000,
                height=500,
                background_color="#211936",
                colormap="Purples",
                max_words=100
            ).generate(teks_gabungan)

            fig, ax = plt.subplots(figsize=(12, 6))

            fig.patch.set_facecolor("#211936")

            ax.imshow(
                wordcloud,
                interpolation="bilinear"
            )

            ax.axis("off")

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.warning("Tidak ada kata yang dapat ditampilkan.")

    # --------------------------------------------------------
    # TAB 3: FREKUENSI KATA
    # --------------------------------------------------------

    with tab3:

        st.markdown("### 15 Kata Paling Sering Muncul")

        semua_kata = " ".join(
            df["teks_bersih"].dropna().astype(str)
        ).split()

        frekuensi = Counter(
            semua_kata
        ).most_common(15)

        if frekuensi:

            kata_df = pd.DataFrame(
                frekuensi,
                columns=["Kata", "Frekuensi"]
            )

            fig, ax = plt.subplots(figsize=(10, 6))

            fig.patch.set_facecolor("#211936")
            ax.set_facecolor("#211936")

            ax.barh(
                kata_df["Kata"][::-1],
                kata_df["Frekuensi"][::-1],
                color="#9b6bd3"
            )

            ax.set_title(
                "15 Kata Paling Sering Muncul",
                color="white"
            )

            ax.set_xlabel("Frekuensi", color="white")
            ax.tick_params(colors="white")

            st.pyplot(fig)
            plt.close(fig)

            st.dataframe(
                kata_df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning("Tidak ada kata yang dapat dianalisis.")


# ============================================================
# 15. MENU UJI SENTIMEN TEKS
# ============================================================

elif menu == "Uji Sentimen Teks":

    st.markdown("## Uji Sentimen Komentar")

    st.write(
        "Masukkan komentar secara manual untuk mengetahui "
        "apakah komentar tersebut termasuk sentimen positif "
        "atau negatif."
    )

    st.info(
        "Model multilingual digunakan untuk menganalisis "
        "teks dalam berbagai bahasa."
    )

    teks_input = st.text_area(
        "Masukkan komentar:",
        placeholder="Contoh: Aplikasi Viu sangat bagus dan mudah digunakan.",
        height=150
    )

    if st.button(
        "Analisis Sentimen",
        use_container_width=True
    ):

        if not teks_input.strip():

            st.warning(
                "Silakan masukkan komentar terlebih dahulu."
            )

        else:

            try:

                with st.spinner(
                    "Sedang menganalisis sentimen komentar..."
                ):

                    (
                        hasil,
                        persen_pos,
                        persen_neg,
                        persen_netral
                    ) = prediksi_sentimen(teks_input)

                st.markdown("---")
                st.markdown("### Hasil Analisis")

                if hasil == "Positif":
                    st.success("Hasil Prediksi: POSITIF")

                else:
                    st.error("Hasil Prediksi: NEGATIF")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Persentase Positif",
                        f"{persen_pos:.2f}%"
                    )

                with col2:

                    st.metric(
                        "Persentase Negatif",
                        f"{persen_neg:.2f}%"
                    )

                st.markdown("### Perbandingan Skor")

                skor_df = pd.DataFrame({
                    "Sentimen": ["Positif", "Negatif"],
                    "Persentase": [
                        persen_pos,
                        persen_neg
                    ]
                })

                st.bar_chart(
                    skor_df.set_index("Sentimen")
                )

                if persen_netral > 50:

                    st.warning(
                        "Model memberikan skor netral yang cukup tinggi. "
                        "Persentase positif dan negatif di atas merupakan "
                        "hasil normalisasi kedua kelas."
                    )

                st.caption(
                    "Persentase positif dan negatif dinormalisasi "
                    "berdasarkan gabungan skor kedua kelas, bukan "
                    "probabilitas mentah terhadap seluruh kelas."
                )

            except Exception as e:

                st.error(
                    f"Terjadi kesalahan saat memproses teks: {e}"
                )


# ============================================================
# 16. FOOTER
# ============================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#a99abb; padding:15px;">
    <p>VIU SENTIMENT ANALYSIS DASHBOARD</p>
    <p>Analisis Sentimen Komentar Pengguna Aplikasi Viu</p>
</div>
""", unsafe_allow_html=True)
