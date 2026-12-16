import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
import os

from collections import Counter
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory


# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="VIU Sentiment Dashboard",
    page_icon="🎬",
    layout="wide"
)


# ==========================================
# DESAIN DASHBOARD
# ==========================================

st.markdown("""
<style>
.stApp {
    background: #100d1c;
    color: white;
}

[data-testid="stSidebar"] {
    background: #1b1430;
}

h1, h2, h3 {
    color: white;
}

.stButton > button {
    background: linear-gradient(90deg, #6c35a8, #32145e);
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
}

.stButton > button:hover {
    background: #8b50ca;
    color: white;
}

div[data-testid="stMetric"] {
    background: #241b3b;
    padding: 20px;
    border-radius: 12px;
}

.hero {
    background: linear-gradient(120deg, #6c35a8, #32145e);
    padding: 30px;
    border-radius: 15px;
    text-align: center;
    margin-bottom: 25px;
}

.result-box {
    background: #241b3b;
    padding: 20px;
    border-radius: 12px;
    margin-top: 15px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# PREPROCESSING TEKS
# ==========================================

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ==========================================
# MEMBACA DATA EXCEL
# ==========================================

FILE_EXCEL = "data_viu.xlsx"

@st.cache_data
def load_data():
    df = pd.read_excel(FILE_EXCEL)

    df.columns = df.columns.str.strip().str.lower()

    if "komentar" not in df.columns or "rating" not in df.columns:
        raise ValueError(
            "Excel harus memiliki kolom komentar dan rating."
        )

    df["rating"] = pd.to_numeric(
        df["rating"], errors="coerce"
    )

    df["komentar"] = df["komentar"].fillna("").astype(str)

    df = df[
        df["rating"].isin([1, 5]) &
        (df["komentar"].str.strip() != "")
    ].copy()

    df["sentimen"] = df["rating"].map({
        1: "Negatif",
        5: "Positif"
    })

    return df


# ==========================================
# MEMBUAT MODEL MACHINE LEARNING
# ==========================================

@st.cache_resource
def train_model(texts, labels):

    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        max_features=10000,
        min_df=1
    )

    X = vectorizer.fit_transform(texts)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )

    model.fit(X, labels)

    return vectorizer, model


# ==========================================
# MEMUAT DATA DAN MODEL
# ==========================================

if not os.path.exists(FILE_EXCEL):
    st.error(
        "File data_viu.xlsx tidak ditemukan. "
        "Pastikan file Excel berada dalam folder yang sama dengan app.py."
    )
    st.stop()

try:
    df = load_data()

    if df.empty:
        st.error("Data komentar tidak ditemukan.")
        st.stop()

    if df["sentimen"].nunique() < 2:
        st.error("Data harus memiliki rating 1 dan rating 5.")
        st.stop()

    texts = tuple(df["komentar"].tolist())
    labels = tuple(df["sentimen"].tolist())

    vectorizer, model = train_model(texts, labels)

except Exception as e:
    st.error(f"Terjadi kesalahan saat membaca data: {e}")
    st.stop()


# ==========================================
# SIDEBAR MENU
# ==========================================

st.sidebar.title("🎬 VIU Dashboard")

menu = st.sidebar.radio(
    "Navigasi Menu",
    [
        "Beranda",
        "Persentase Sentimen",
        "Diagram Sentimen",
        "Word Cloud",
        "Frekuensi Kata",
        "Cek Sentimen Komentar",
        "Data Komentar",
        "Download Hasil Analisis"
    ]
)


# ==========================================
# MENGHITUNG SENTIMEN
# ==========================================

total = len(df)

positif = len(df[df["sentimen"] == "Positif"])
negatif = len(df[df["sentimen"] == "Negatif"])

persen_positif = positif / total * 100
persen_negatif = negatif / total * 100


# ==========================================
# BERANDA
# ==========================================

if menu == "Beranda":

    st.markdown("""
    <div class="hero">
        <h1>VIU SENTIMENT DASHBOARD</h1>
        <p>Analisis Sentimen Komentar Pengguna Aplikasi Viu</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Ringkasan Data")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Komentar", total)
    col2.metric("Sentimen Positif", positif)
    col3.metric("Sentimen Negatif", negatif)

    st.write("")
    st.info(
        "Dashboard ini digunakan untuk menganalisis "
        "komentar pengguna aplikasi Viu berdasarkan rating."
    )


# ==========================================
# PERSENTASE SENTIMEN
# ==========================================

elif menu == "Persentase Sentimen":

    st.title("Persentase Sentimen")

    col1, col2 = st.columns(2)

    col1.metric(
        "Positif",
        f"{persen_positif:.2f}%"
    )

    col2.metric(
        "Negatif",
        f"{persen_negatif:.2f}%"
    )


# ==========================================
# DIAGRAM SENTIMEN
# ==========================================

elif menu == "Diagram Sentimen":

    st.title("Diagram Sentimen")

    fig, ax = plt.subplots()

    ax.pie(
        [positif, negatif],
        labels=["Positif", "Negatif"],
        autopct="%1.2f%%",
        startangle=90
    )

    ax.set_title("Perbandingan Sentimen Komentar Viu")

    st.pyplot(fig)


# ==========================================
# WORD CLOUD
# ==========================================

elif menu == "Word Cloud":

    st.title("Word Cloud Komentar Viu")

    factory = StopWordRemoverFactory()
    stopwords = set(factory.get_stop_words())

    # Mempertahankan kata negasi
    stopwords -= {
        "tidak", "bukan", "belum",
        "kurang", "jangan", "tak"
    }

    semua_komentar = " ".join(df["komentar"].tolist())

    wordcloud = WordCloud(
        width=1200,
        height=600,
        background_color="#100d1c",
        stopwords=stopwords
    ).generate(semua_komentar)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")

    st.pyplot(fig)


# ==========================================
# FREKUENSI KATA
# ==========================================

elif menu == "Frekuensi Kata":

    st.title("Frekuensi Kata")

    factory = StopWordRemoverFactory()
    stopwords = set(factory.get_stop_words())

    stopwords -= {
        "tidak", "bukan", "belum",
        "kurang", "jangan", "tak"
    }

    semua_komentar = " ".join(
        df["komentar"].tolist()
    )

    kata = re.findall(
        r"\b[a-zA-Z]+\b",
        clean_text(semua_komentar)
    )

    kata = [
        k for k in kata
        if k not in stopwords and len(k) > 2
    ]

    frekuensi = Counter(kata).most_common(10)

    if frekuensi:

        kata_df = pd.DataFrame(
            frekuensi,
            columns=["Kata", "Frekuensi"]
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.bar(
            kata_df["Kata"],
            kata_df["Frekuensi"]
        )

        ax.set_title("10 Kata yang Paling Sering Muncul")
        ax.set_xlabel("Kata")
        ax.set_ylabel("Jumlah Kemunculan")

        plt.xticks(rotation=45)

        st.pyplot(fig)


# ==========================================
# CEK SENTIMEN KOMENTAR
# ==========================================

elif menu == "Cek Sentimen Komentar":

    st.title("Cek Sentimen Komentar")

    st.write(
        "Masukkan komentar untuk mengetahui apakah "
        "komentar tersebut termasuk positif atau negatif."
    )

    komentar_input = st.text_area(
        "Masukkan komentar di sini:",
        placeholder="Contoh: Aplikasi Viu sangat bagus dan filmnya menarik...",
        height=150
    )

    if st.button("Analisis Sentimen"):

        if not komentar_input.strip():

            st.warning("Silakan masukkan komentar terlebih dahulu.")

        else:

            komentar_bersih = clean_text(komentar_input)

            if not komentar_bersih:
                st.warning("Komentar tidak berisi teks yang dapat dianalisis.")

            else:

                data_baru = vectorizer.transform(
                    [komentar_input]
                )

                prediksi = model.predict(data_baru)[0]

                probabilitas = model.predict_proba(
                    data_baru
                )[0]

                kelas = list(model.classes_)

                persen_pos = probabilitas[
                    kelas.index("Positif")
                ] * 100

                persen_neg = probabilitas[
                    kelas.index("Negatif")
                ] * 100

                st.markdown(
                    '<div class="result-box">',
                    unsafe_allow_html=True
                )

                st.subheader("Hasil Analisis")

                if prediksi == "Positif":
                    st.success("Hasil Prediksi: POSITIF")
                else:
                    st.error("Hasil Prediksi: NEGATIF")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Kemungkinan Positif",
                    f"{persen_pos:.2f}%"
                )

                col2.metric(
                    "Kemungkinan Negatif",
                    f"{persen_neg:.2f}%"
                )

                st.write("")

                st.write("Persentase Prediksi Positif")
                st.progress(float(persen_pos / 100))

                st.write("Persentase Prediksi Negatif")
                st.progress(float(persen_neg / 100))

                st.caption(
                    "Persentase merupakan tingkat keyakinan "
                    "model berdasarkan pola komentar pada data latih."
                )

                st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# DATA KOMENTAR
# ==========================================

elif menu == "Data Komentar":

    st.title("Data Komentar Viu")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.write("Total data:", total)


# ==========================================
# DOWNLOAD HASIL ANALISIS
# ==========================================

elif menu == "Download Hasil Analisis":

    st.title("Download Hasil Analisis")

    st.write(
        "Unduh data komentar yang sudah diberi label sentimen."
    )

    file_excel = df.to_excel(
        index=False,
        engine="openpyxl"
    )

    import io

    buffer = io.BytesIO()

    df.to_excel(
        buffer,
        index=False,
        engine="openpyxl"
    )

    st.download_button(
        label="Download Excel",
        data=buffer.getvalue(),
        file_name="hasil_analisis_viu.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
