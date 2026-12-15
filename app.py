import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re

from collections import Counter
from wordcloud import WordCloud
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from io import BytesIO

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
    background-color: #100d1c;
    color: #ffffff;
}

[data-testid="stHeader"] {
    background-color: #100d1c;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg, #6c35a8, #32145e);
    padding: 32px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin-bottom: 8px;
}

.hero p {
    color: #eee3ff;
    font-size: 16px;
}

.stat-card {
    background: #211a32;
    border: 1px solid #40305c;
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    min-height: 125px;
}

.stat-title {
    color: #c7b8dc;
    font-size: 14px;
}

.stat-value {
    color: white;
    font-size: 30px;
    font-weight: bold;
    margin-top: 8px;
}

.section-title {
    color: white;
    font-size: 23px;
    font-weight: bold;
    margin-top: 25px;
    margin-bottom: 15px;
}

.info-card {
    background: #211a32;
    border: 1px solid #40305c;
    padding: 20px;
    border-radius: 15px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #40305c;
    border-radius: 10px;
}

.stDownloadButton button {
    background: #7138b5;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 22px;
    font-weight: bold;
}

.stDownloadButton button:hover {
    background: #8b52d0;
    color: white;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# MEMBACA DATA
# ==========================================

try:
    df = pd.read_excel("data_viu.xlsx")
except Exception as e:
    st.error(f"File data_viu.xlsx tidak dapat dibaca: {e}")
    st.stop()

# Memeriksa kolom
kolom_wajib = ["rating", "komentar"]

if not all(k in df.columns for k in kolom_wajib):
    st.error("Kolom rating atau komentar tidak ditemukan dalam file Excel.")
    st.stop()

# ==========================================
# KLASIFIKASI SENTIMEN
# ==========================================

df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

df["sentimen"] = df["rating"].apply(
    lambda x: "Negatif" if x == 1
    else "Positif" if x == 5
    else "Tidak Diketahui"
)

data = df[df["rating"].isin([1, 5])].copy()

total = len(data)
negatif = (data["sentimen"] == "Negatif").sum()
positif = (data["sentimen"] == "Positif").sum()

persen_negatif = negatif / total * 100 if total else 0
persen_positif = positif / total * 100 if total else 0

# ==========================================
# HEADER DASHBOARD
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🎬 VIU SENTIMENT DASHBOARD</h1>
    <p>Dashboard Analisis Sentimen Komentar Pengguna
    Aplikasi VIU</p>
    <p>Visualisasi data komentar berdasarkan rating pengguna</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# RINGKASAN DATA
# ==========================================

st.markdown('<div class="section-title">📊 Ringkasan Analisis</div>',
            unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-title">TOTAL KOMENTAR</div>
        <div class="stat-value">{total:,}</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-title">KOMENTAR NEGATIF</div>
        <div class="stat-value">{negatif:,}</div>
        <div class="stat-title">{persen_negatif:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-title">KOMENTAR POSITIF</div>
        <div class="stat-value">{positif:,}</div>
        <div class="stat-title">{persen_positif:.2f}%</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ==========================================
# DIAGRAM SENTIMEN
# ==========================================

st.markdown('<div class="section-title">📈 Distribusi Sentimen</div>',
            unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])

with col1:
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor("#211a32")
    ax.set_facecolor("#211a32")

    if total:
        ax.pie(
            [negatif, positif],
            labels=["Negatif", "Positif"],
            autopct="%1.2f%%",
            startangle=90,
            colors=["#ed5475", "#42c9a5"],
            textprops={"color": "white", "fontsize": 11},
            wedgeprops={"width": 0.42, "edgecolor": "#211a32"}
        )
        ax.text(0, 0, f"{total}\nKomentar",
                ha="center", va="center",
                color="white", fontsize=15, fontweight="bold")
    else:
        ax.text(0.5, 0.5, "Tidak ada data",
                ha="center", va="center", color="white")

    ax.axis("equal")
    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("### Hasil Analisis")

    st.markdown(f"""
    **🔴 Sentimen Negatif**

    {negatif:,} komentar ({persen_negatif:.2f}%)

    **🟢 Sentimen Positif**

    {positif:,} komentar ({persen_positif:.2f}%)

    ---
    Analisis dilakukan berdasarkan rating pengguna:
    - Rating 1 bintang = Negatif
    - Rating 5 bintang = Positif
    """)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# ==========================================
# PREPROCESSING KATA
# ==========================================

st.markdown('<div class="section-title">☁️ Word Cloud</div>',
            unsafe_allow_html=True)

factory = StopWordRemoverFactory()
stopwords = set(factory.get_stop_words())

stopwords.update([
    "viu", "aplikasi", "nya", "yg", "aja",
    "sih", "banget", "dong", "deh", "kok",
    "udah", "sudah", "saya", "aku", "ini", "itu"
])

teks = " ".join(data["komentar"].dropna().astype(str))
teks = teks.lower()
teks = re.sub(r"[^a-zA-Z\s]", " ", teks)

kata = teks.split()

kata_bersih = [
    k for k in kata
    if k not in stopwords and len(k) > 2
]

col1, col2 = st.columns([1.5, 1])

with col1:
    if kata_bersih:
        wc = WordCloud(
            width=1200,
            height=600,
            background_color="#211a32",
            max_words=50,
            colormap="plasma",
            collocations=False
        ).generate(" ".join(kata_bersih))

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor("#211a32")
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Tidak ada kata yang dapat ditampilkan.")

with col2:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    st.markdown("### Tentang Word Cloud")
    st.write(
        "Word Cloud menampilkan kata-kata yang paling sering "
        "muncul dalam komentar pengguna. Semakin besar ukuran "
        "kata, semakin sering kata tersebut ditemukan."
    )
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# ==========================================
# FREKUENSI KATA
# ==========================================

st.markdown('<div class="section-title">📊 Frekuensi Kata Terbanyak</div>',
            unsafe_allow_html=True)

frekuensi = Counter(kata_bersih)

df_kata = pd.DataFrame(
    frekuensi.most_common(15),
    columns=["Kata", "Jumlah Kemunculan"]
)

if not df_kata.empty:
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#211a32")
    ax.set_facecolor("#211a32")

    ax.barh(
        df_kata["Kata"][::-1],
        df_kata["Jumlah Kemunculan"][::-1],
        color="#a879e8"
    )

    ax.set_xlabel("Jumlah Kemunculan", color="white")
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#777777")
    ax.spines["left"].set_color("#777777")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(df_kata, use_container_width=True, hide_index=True)
else:
    st.info("Belum ada frekuensi kata.")

st.markdown("---")

# ==========================================
# DATA KOMENTAR
# ==========================================

st.markdown('<div class="section-title">💬 Data Komentar Pengguna</div>',
            unsafe_allow_html=True)

filter_sentimen = st.selectbox(
    "Filter berdasarkan sentimen",
    ["Semua", "Negatif", "Positif"]
)

if filter_sentimen == "Semua":
    data_tampil = data
else:
    data_tampil = data[data["sentimen"] == filter_sentimen]

st.caption(f"Menampilkan {len(data_tampil)} komentar")

st.dataframe(
    data_tampil[["komentar", "rating", "sentimen"]],
    use_container_width=True,
    hide_index=True
)

# ==========================================
# DOWNLOAD HASIL ANALISIS
# ==========================================

st.markdown("---")

st.markdown('<div class="section-title">📥 Unduh Hasil Analisis</div>',
            unsafe_allow_html=True)

output = BytesIO()

with pd.ExcelWriter(output, engine="openpyxl") as writer:

    data.to_excel(
        writer,
        sheet_name="Data Sentimen",
        index=False
    )

    pd.DataFrame({
        "Kategori": ["Negatif", "Positif"],
        "Jumlah": [negatif, positif],
        "Persentase": [
            round(persen_negatif, 2),
            round(persen_positif, 2)
        ]
    }).to_excel(
        writer,
        sheet_name="Hasil Sentimen",
        index=False
    )

    df_kata.to_excel(
        writer,
        sheet_name="Frekuensi Kata",
        index=False
    )

st.download_button(
    label="📥 Download Hasil Analisis Excel",
    data=output.getvalue(),
    file_name="Hasil_Analisis_VIU.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#a99abf; padding:15px;">
    <b>VIU SENTIMENT DASHBOARD</b><br>
    Analisis Sentimen Komentar Pengguna Aplikasi VIU<br>
    <small>Proyek Informatika Sosial</small>
</div>
""", unsafe_allow_html=True)
