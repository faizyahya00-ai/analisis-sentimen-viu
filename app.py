import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re
import os
import io

from collections import Counter
from wordcloud import WordCloud
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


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
# NORMALISASI TEKS
# ==========================================

def normalize_text(text):

    text = str(text).lower().strip()

    text = re.sub(r"http\S+|www\S+", " ", text)

    replacements = {
        "aplikasi nya": "aplikasinya",
        "jurang menari": "jarang menarik",
        "gak": "tidak",
        "gk": "tidak",
        "ga": "tidak",
        "nggak": "tidak",
        "enggak": "tidak",
        "ngga": "tidak",
        "tdk": "tidak",
        "bgt": "banget",
        "bgs": "bagus",
        "lemot": "lambat"
    }

    for old, new in replacements.items():
        text = re.sub(
            r"\b" + re.escape(old) + r"\b",
            new,
            text
        )

    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ==========================================
# KAMUS SENTIMEN
# ==========================================

positive_words = {
    "bagus", "baik", "mantap", "keren", "menarik",
    "suka", "senang", "puas", "terbaik", "nyaman",
    "mudah", "cepat", "lancar", "indah", "seru",
    "menyenangkan", "memuaskan", "recommended",
    "rekomendasi", "favorit", "hebat", "sempurna",
    "berkualitas", "membantu", "terhibur", "worth",
    "murah", "stabil", "responsif", "lengkap",
    "bagusnya", "terjangkau", "asyik", "asik",
    "kualitas"
}

negative_words = {
    "jelek", "buruk", "lambat", "lemot", "error",
    "kecewa", "mengecewakan", "bosan", "membosankan",
    "susah", "sulit", "mahal", "parah", "payah",
    "rusak", "gagal", "gangguan", "bermasalah",
    "buram", "lag", "buffering", "macet",
    "menyebalkan", "mengganggu", "menurun",
    "lamban", "terganggu", "kehabisan", "hilang",
    "membingungkan", "ribet", "rumit", "menyesal",
    "zonk", "sampah"
}

negation_words = {
    "tidak", "bukan", "belum", "kurang",
    "tak", "jangan"
}

intensifiers = {
    "sangat", "banget", "amat", "terlalu",
    "begitu", "sekali"
}

phrase_sentiment = {
    "tidak bagus": -2,
    "tidak baik": -2,
    "tidak menarik": -2,
    "tidak suka": -2,
    "tidak nyaman": -2,
    "tidak lancar": -2,
    "tidak puas": -2,
    "tidak mengecewakan": 2,
    "tidak buruk": 1,
    "sangat bagus": 2,
    "sangat baik": 2,
    "sangat menarik": 2,
    "sangat jelek": -2,
    "sangat buruk": -2,
    "sangat lambat": -2,
    "banyak iklan": -2,
    "iklan terus": -2,
    "sering error": -2,
    "jarang menarik": -2,
    "tidak bisa": -2,
    "tidak dapat": -2,
    "susah digunakan": -2,
    "mudah digunakan": 2,
    "sangat puas": 2,
    "sangat kecewa": -2
}


# ==========================================
# ANALISIS KAMUS SENTIMEN
# ==========================================

def dictionary_analysis(text):

    text = normalize_text(text)

    positive_score = 0
    negative_score = 0

    for phrase, score in phrase_sentiment.items():

        if phrase in text:

            if score > 0:
                positive_score += abs(score)
            else:
                negative_score += abs(score)

            text = text.replace(phrase, " ")

    words = text.split()

    for i, word in enumerate(words):

        if word in negation_words:
            continue

        if word in positive_words:
            score = 1

        elif word in negative_words:
            score = -1

        else:
            continue

        previous_words = words[max(0, i - 3):i]

        if any(w in negation_words for w in previous_words):
            score *= -1

        if any(w in intensifiers for w in previous_words):
            score *= 1.5

        if score > 0:
            positive_score += score
        else:
            negative_score += abs(score)

    total_score = positive_score + negative_score

    if total_score == 0:
        return None, 0

    dictionary_probability = (
        positive_score + 1
    ) / (
        total_score + 2
    )

    return dictionary_probability, total_score


# ==========================================
# MEMBACA DATA EXCEL
# ==========================================

FILE_EXCEL = "data_viu.xlsx"


@st.cache_data
def load_data():

    df = pd.read_excel(FILE_EXCEL)

    df.columns = df.columns.str.strip().str.lower()

    if "komentar" not in df.columns:
        raise ValueError("Kolom komentar tidak ditemukan.")

    if "rating" not in df.columns:
        raise ValueError("Kolom rating tidak ditemukan.")

    df["rating"] = pd.to_numeric(
        df["rating"],
        errors="coerce"
    )

    df["komentar"] = (
        df["komentar"]
        .fillna("")
        .astype(str)
    )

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
# MACHINE LEARNING
# ==========================================

@st.cache_resource
def train_model(texts, labels):

    vectorizer = TfidfVectorizer(
        preprocessor=normalize_text,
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
        "Pastikan file Excel berada satu folder dengan app.py."
    )

    st.stop()


try:

    df = load_data()

    if df.empty:
        st.error("Data komentar tidak ditemukan.")
        st.stop()

    if df["sentimen"].nunique() < 2:
        st.error("Data harus memiliki rating 1 dan 5.")
        st.stop()

    texts = tuple(df["komentar"].tolist())
    labels = tuple(df["sentimen"].tolist())

    vectorizer, model = train_model(
        texts,
        labels
    )

except Exception as e:

    st.error(f"Terjadi kesalahan: {e}")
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

positif = len(
    df[df["sentimen"] == "Positif"]
)

negatif = len(
    df[df["sentimen"] == "Negatif"]
)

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

    st.info(
        "Dashboard ini digunakan untuk menganalisis "
        "komentar pengguna aplikasi Viu berdasarkan rating "
        "dan menyediakan fitur prediksi sentimen komentar baru."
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

    ax.set_title(
        "Perbandingan Sentimen Komentar Viu"
    )

    st.pyplot(fig)


# ==========================================
# WORD CLOUD
# ==========================================

elif menu == "Word Cloud":

    st.title("Word Cloud Komentar Viu")

    factory = StopWordRemoverFactory()

    stopwords = set(
        factory.get_stop_words()
    )

    stopwords -= {
        "tidak", "bukan", "belum",
        "kurang", "jangan", "tak"
    }

    semua_komentar = " ".join(
        df["komentar"].tolist()
    )

    wordcloud = WordCloud(
        width=1200,
        height=600,
        background_color="#100d1c",
        stopwords=stopwords
    ).generate(semua_komentar)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.imshow(
        wordcloud,
        interpolation="bilinear"
    )

    ax.axis("off")

    st.pyplot(fig)


# ==========================================
# FREKUENSI KATA
# ==========================================

elif menu == "Frekuensi Kata":

    st.title("Frekuensi Kata")

    factory = StopWordRemoverFactory()

    stopwords = set(
        factory.get_stop_words()
    )

    stopwords -= {
        "tidak", "bukan", "belum",
        "kurang", "jangan", "tak"
    }

    semua_komentar = " ".join(
        df["komentar"].tolist()
    )

    kata = re.findall(
        r"\b[a-zA-Z]+\b",
        normalize_text(semua_komentar)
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

        ax.set_title(
            "10 Kata yang Paling Sering Muncul"
        )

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
        "Masukkan komentar untuk mengetahui "
        "prediksi sentimen positif atau negatif."
    )

    komentar_input = st.text_area(
        "Masukkan komentar di sini:",
        placeholder=(
            "Contoh: Aplikasi Viu sangat bagus "
            "dan filmnya menarik..."
        ),
        height=150
    )

    if st.button("Analisis Sentimen"):

        if not komentar_input.strip():

            st.warning(
                "Silakan masukkan komentar terlebih dahulu."
            )

        else:

            komentar_bersih = normalize_text(
                komentar_input
            )

            if not komentar_bersih:

                st.warning(
                    "Komentar tidak berisi teks yang dapat dianalisis."
                )

            else:

                data_baru = vectorizer.transform(
                    [komentar_input]
                )

                probabilitas_ml = model.predict_proba(
                    data_baru
                )[0]

                kelas = list(model.classes_)

                ml_positive = probabilitas_ml[
                    kelas.index("Positif")
                ]

                dictionary_probability, evidence = (
                    dictionary_analysis(komentar_input)
                )

                if dictionary_probability is not None:

                    dictionary_weight = min(
                        0.67,
                        0.35 + (0.08 * evidence)
                    )

                    ml_weight = 1 - dictionary_weight

                    final_positive = (
                        ml_positive * ml_weight
                        +
                        dictionary_probability * dictionary_weight
                    )

                else:

                    final_positive = ml_positive

                final_negative = 1 - final_positive

                if final_positive >= 0.5:
                    prediksi = "Positif"
                else:
                    prediksi = "Negatif"

                persen_pos = final_positive * 100
                persen_neg = final_negative * 100

                st.markdown(
                    '<div class="result-box">',
                    unsafe_allow_html=True
                )

                st.subheader("Hasil Analisis Sentimen")

                if prediksi == "Positif":

                    st.success(
                        "Hasil Prediksi: POSITIF"
                    )

                else:

                    st.error(
                        "Hasil Prediksi: NEGATIF"
                    )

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

                st.write("Persentase Positif")
                st.progress(float(final_positive))

                st.write("Persentase Negatif")
                st.progress(float(final_negative))

                st.markdown(
                    "</div>",
                    unsafe_allow_html=True
                )

                st.caption(
                    "Metode analisis: gabungan Machine Learning "
                    "dan kamus sentimen. Persentase merupakan "
                    "estimasi prediksi, bukan jaminan akurasi."
                )

                with st.expander("Lihat rincian analisis"):

                    st.write(
                        f"Prediksi Machine Learning: "
                        f"{ml_positive * 100:.2f}% positif"
                    )

                    if dictionary_probability is not None:

                        st.write(
                            f"Prediksi kamus sentimen: "
                            f"{dictionary_probability * 100:.2f}% positif"
                        )

                        st.write(
                            f"Jumlah bukti kata/frasa sentimen: {evidence}"
                        )

                    else:

                        st.write(
                            "Kamus tidak menemukan kata sentimen "
                            "yang dikenali. Prediksi menggunakan "
                            "Machine Learning."
                        )


# ==========================================
# DATA KOMENTAR
# ==========================================

elif menu == "Data Komentar":

    st.title("Data Komentar Viu")

    st.dataframe(
        df,
        use_container_width=True
    )

    st.write(
        "Total data:",
        total
    )


# ==========================================
# DOWNLOAD HASIL ANALISIS
# ==========================================

elif menu == "Download Hasil Analisis":

    st.title("Download Hasil Analisis")

    st.write(
        "Unduh data komentar yang sudah diberi label sentimen."
    )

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
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        )
    )
