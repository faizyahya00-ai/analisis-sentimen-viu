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
    page_title="VIU Sentiment Analytics",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. TEMA DAN CSS WEBSITE
# ============================================================

st.markdown("""
<style>

/* Background utama */
.stApp {
    background-color: #080d18;
    color: #f1f5f9;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #0d1728;
    border-right: 1px solid #1e3555;
}

[data-testid="stSidebar"] h2 {
    color: #60a5fa;
}

/* Header */
.hero {
    background: linear-gradient(
        120deg,
        #102a50 0%,
        #123e70 55%,
        #075985 100%
    );
    padding: 38px;
    border-radius: 18px;
    border: 1px solid #24517c;
    margin-bottom: 28px;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.25);
}

.hero h1 {
    color: #ffffff;
    font-size: 34px;
    font-weight: 750;
    margin-bottom: 10px;
}

.hero p {
    color: #cbdcf2;
    font-size: 15px;
    margin-bottom: 0;
}

/* Kartu statistik */
.metric-card {
    background: linear-gradient(
        145deg,
        #111e32,
        #14243d
    );
    border: 1px solid #263f60;
    border-radius: 14px;
    padding: 22px;
    min-height: 125px;
    box-shadow: 0 5px 18px rgba(0, 0, 0, 0.18);
}

.metric-label {
    color: #9db5d1;
    font-size: 14px;
    margin-bottom: 12px;
}

.metric-value {
    color: #60a5fa;
    font-size: 31px;
    font-weight: 750;
}

/* Panel */
.panel {
    background-color: #101b2d;
    border: 1px solid #263c59;
    border-radius: 14px;
    padding: 22px;
}

/* Judul */
h1, h2, h3 {
    color: #dbeafe;
}

p, label {
    color: #d1d9e6;
}

/* Tombol */
.stButton > button {
    background: linear-gradient(
        90deg,
        #155eaa,
        #2563eb
    );
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 18px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #3b82f6;
    color: white;
    border: none;
}

/* Input */
.stTextInput input,
.stTextArea textarea {
    background-color: #111d30;
    color: white;
    border: 1px solid #2b4568;
    border-radius: 8px;
}

/* Selectbox */
.stSelectbox div[data-baseweb="select"] > div {
    background-color: #111d30;
    border-color: #2b4568;
}

/* Tabel */
[data-testid="stDataFrame"] {
    border: 1px solid #263c59;
    border-radius: 10px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    border-bottom: 1px solid #263c59;
}

.stTabs [data-baseweb="tab"] {
    color: #a9bfd9;
}

.stTabs [aria-selected="true"] {
    color: #60a5fa !important;
}

/* Garis pemisah */
hr {
    border-color: #263c59;
}

/* Footer */
.footer {
    text-align: center;
    padding: 20px;
    color: #8297b2;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. PEMBERSIHAN TEKS
# ============================================================

factory = StopWordRemoverFactory()

stop_words = set(factory.get_stop_words())

stop_words.update([
    "yg", "aja", "sih", "nya", "nih",
    "deh", "dong", "banget", "kok",
    "ya", "the", "is", "are", "was",
    "were", "a", "an", "of", "to",
    "for", "with"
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
# 4. MEMPROSES DATASET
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

    data = data.dropna(
        subset=["rating"]
    ).copy()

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
        "Pastikan file data_viu.xlsx berada "
        "dalam folder yang sama dengan app.py."
    )

    st.stop()


# ============================================================
# 6. PERHITUNGAN DATA SENTIMEN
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
# 7. FUNGSI EXPORT EXCEL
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
# 8. MODEL MULTILINGUAL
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

    if skor_positif == 0 and skor_negatif == 0:

        raise ValueError(
            "Label keluaran model tidak dikenali."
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
# 10. SIDEBAR NAVIGASI
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 0 20px 0;">
            <h2 style="margin-bottom: 2px;">
                VIU ANALYTICS
            </h2>
            <p style="color:#8faacb; font-size:12px;">
                SENTIMENT DASHBOARD
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### Navigasi")

    menu = st.radio(
        "Pilih Halaman",
        [
            "Dashboard",
            "Data Komentar",
            "Visualisasi Sentimen",
            "Uji Sentimen Teks"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### Dataset")

    st.success("Dataset berhasil dimuat.")

    st.metric(
        "Total Komentar",
        f"{total_data:,}"
    )

    st.caption(
        "Sumber data: Komentar pengguna aplikasi Viu"
    )


# ============================================================
# 11. HEADER UTAMA
# ============================================================

st.markdown("""
<div class="hero">
    <h1>Analisis Sentimen Aplikasi Viu</h1>
    <p>
        Platform analisis komentar pengguna untuk mengetahui
        tanggapan dan pengalaman pengguna aplikasi Viu.
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 12. HALAMAN DASHBOARD
# ============================================================

if menu == "Dashboard":

    st.markdown("## Dashboard Analisis")

    st.write(
        "Ringkasan hasil analisis sentimen komentar "
        "pengguna aplikasi Viu."
    )

    st.markdown("")

    # Kartu statistik

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">
                    TOTAL KOMENTAR
                </div>
                <div class="metric-value">
                    {total_data:,}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">
                    SENTIMEN POSITIF
                </div>
                <div class="metric-value">
                    {jumlah_positif:,}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">
                    SENTIMEN NEGATIF
                </div>
                <div class="metric-value">
                    {jumlah_negatif:,}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    # Diagram dan persentase

    st.markdown("### Distribusi Sentimen")

    col1, col2 = st.columns([1.2, 1])

    with col1:

        if total_diketahui > 0:

            fig, ax = plt.subplots(figsize=(7, 4))

            fig.patch.set_facecolor("#101b2d")
            ax.set_facecolor("#101b2d")

            ax.pie(
                [jumlah_positif, jumlah_negatif],
                labels=["Positif", "Negatif"],
                autopct="%1.1f%%",
                startangle=90,
                colors=["#38bdf8", "#2563eb"],
                textprops={
                    "color": "white",
                    "fontsize": 11
                },
                wedgeprops={
                    "width": 0.42,
                    "edgecolor": "#101b2d"
                }
            )

            ax.set_title(
                "Persentase Sentimen",
                color="white",
                fontsize=14,
                pad=15
            )

            st.pyplot(fig)
            plt.close(fig)

        else:

            st.warning("Belum ada data sentimen.")

    with col2:

        st.markdown(
            f"""
            <div class="panel">
                <h3>Ringkasan Sentimen</h3>
                <br>
                <p style="color:#38bdf8;">
                    SENTIMEN POSITIF
                </p>
                <h2>{persen_positif:.2f}%</h2>
                <p style="color:#94a3b8;">
                    {jumlah_positif:,} komentar
                </p>
                <hr>
                <p style="color:#60a5fa;">
                    SENTIMEN NEGATIF
                </p>
                <h2>{persen_negatif:.2f}%</h2>
                <p style="color:#94a3b8;">
                    {jumlah_negatif:,} komentar
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    # Kesimpulan

    st.markdown("### Kesimpulan Analisis")

    if jumlah_positif > jumlah_negatif:

        st.success(
            "Komentar positif lebih banyak dibandingkan "
            "komentar negatif. Hal ini menunjukkan bahwa "
            "tanggapan positif lebih dominan dalam dataset."
        )

    elif jumlah_negatif > jumlah_positif:

        st.warning(
            "Komentar negatif lebih banyak dibandingkan "
            "komentar positif. Hal ini menunjukkan bahwa "
            "tanggapan negatif lebih dominan dalam dataset."
        )

    else:

        st.info(
            "Jumlah komentar positif dan negatif sama."
        )


# ============================================================
# 13. HALAMAN DATA KOMENTAR
# ============================================================

elif menu == "Data Komentar":

    st.markdown("## Data Komentar Pengguna")

    st.write(
        "Menampilkan kumpulan komentar pengguna aplikasi Viu "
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

    st.markdown("### Pencarian Komentar")

    pencarian = st.text_input(
        "Cari komentar",
        placeholder="Masukkan kata kunci komentar..."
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
        "Kategori Sentimen",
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

    st.markdown(
        f"**Jumlah data ditemukan: {len(data_tampil):,}**"
    )

    st.dataframe(
        data_tampil[kolom_tampil],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Download Data Excel",
        data=buat_excel(data_tampil),
        file_name="data_komentar_viu.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


# ============================================================
# 14. HALAMAN VISUALISASI SENTIMEN
# ============================================================

elif menu == "Visualisasi Sentimen":

    st.markdown("## Visualisasi Sentimen")

    st.write(
        "Visualisasi hasil pengolahan komentar "
        "pengguna aplikasi Viu."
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

        st.markdown("### Perbandingan Jumlah Sentimen")

        if total_diketahui > 0:

            fig, ax = plt.subplots(figsize=(9, 5))

            fig.patch.set_facecolor("#101b2d")
            ax.set_facecolor("#101b2d")

            bars = ax.bar(
                ["Positif", "Negatif"],
                [jumlah_positif, jumlah_negatif],
                color=["#38bdf8", "#2563eb"],
                width=0.5
            )

            ax.set_title(
                "Jumlah Komentar Berdasarkan Sentimen",
                color="white",
                fontsize=14
            )

            ax.set_ylabel(
                "Jumlah Komentar",
                color="white"
            )

            ax.tick_params(colors="white")

            for bar in bars:

                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{int(bar.get_height())}",
                    ha="center",
                    va="bottom",
                    color="white",
                    fontsize=11
                )

            for spine in ax.spines.values():
                spine.set_color("#263c59")

            st.pyplot(fig)
            plt.close(fig)

            st.markdown("### Diagram Persentase Sentimen")

            fig, ax = plt.subplots(figsize=(7, 5))

            fig.patch.set_facecolor("#101b2d")
            ax.set_facecolor("#101b2d")

            ax.pie(
                [jumlah_positif, jumlah_negatif],
                labels=["Positif", "Negatif"],
                autopct="%1.2f%%",
                startangle=90,
                colors=["#38bdf8", "#2563eb"],
                textprops={"color": "white"}
            )

            ax.set_title(
                "Distribusi Persentase Sentimen",
                color="white"
            )

            st.pyplot(fig)
            plt.close(fig)

        else:

            st.warning("Belum ada data sentimen.")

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
                width=1200,
                height=600,
                background_color="#101b2d",
                colormap="Blues",
                max_words=100
            ).generate(teks_gabungan)

            fig, ax = plt.subplots(figsize=(12, 6))

            fig.patch.set_facecolor("#101b2d")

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

            fig.patch.set_facecolor("#101b2d")
            ax.set_facecolor("#101b2d")

            ax.barh(
                kata_df["Kata"][::-1],
                kata_df["Frekuensi"][::-1],
                color="#38bdf8"
            )

            ax.set_title(
                "15 Kata Paling Sering Muncul",
                color="white"
            )

            ax.set_xlabel(
                "Frekuensi",
                color="white"
            )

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
# 15. HALAMAN UJI SENTIMEN TEKS
# ============================================================

elif menu == "Uji Sentimen Teks":

    st.markdown("## Uji Sentimen Komentar")

    st.write(
        "Masukkan komentar untuk mengetahui kecenderungan "
        "sentimen positif atau negatif menggunakan model multilingual."
    )

    st.info(
        "Model dapat membantu menganalisis teks dalam berbagai "
        "bahasa, termasuk Bahasa Indonesia dan Bahasa Inggris."
    )

    teks_input = st.text_area(
        "Masukkan komentar",
        placeholder="Contoh: Aplikasi Viu sangat bagus dan mudah digunakan.",
        height=160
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
                    "Sedang menganalisis komentar..."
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

                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">
                                SKOR POSITIF
                            </div>
                            <div class="metric-value">
                                {persen_pos:.2f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with col2:

                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">
                                SKOR NEGATIF
                            </div>
                            <div class="metric-value">
                                {persen_neg:.2f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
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
# 16. FOOTER WEBSITE
# ============================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <strong style="color:#60a5fa;">
        VIU SENTIMENT ANALYTICS
    </strong>
    <p>
        Dashboard Analisis Sentimen Komentar Pengguna Aplikasi Viu
    </p>
</div>
""", unsafe_allow_html=True)
