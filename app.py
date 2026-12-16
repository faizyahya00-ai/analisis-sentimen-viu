```python
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re

from collections import Counter
from wordcloud import WordCloud
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from io import BytesIO

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="VIU Sentiment Dashboard",
    page_icon="🎬",
    layout="wide"
)

# ==========================================
# 2. DESAIN DASHBOARD
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #100d1c;
    color: white;
}

[data-testid="stHeader"] {
    background-color: #100d1c;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

[data-testid="stSidebar"] {
    background-color: #211a32;
}

.hero {
    background: linear-gradient(120deg, #6c35a8, #32145e);
    padding: 32px;
    border-radius: 18px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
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
    margin-top: 20px;
    margin-bottom: 15px;
}

.info-card {
    background: #211a32;
    border: 1px solid #40305c;
    padding: 20px;
    border-radius: 15px;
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
# 3. MEMBACA DATA EXCEL
# ==========================================

try:
    df = pd.read_excel("data_viu.xlsx")

except Exception as e:
    st.error(f"File data_viu.xlsx tidak dapat dibaca: {e}")
    st.stop()

kolom_wajib = ["rating", "komentar"]

if not all(k in df.columns for k in kolom_wajib):
    st.error("Kolom rating atau komentar tidak ditemukan.")
    st.stop()

# ==========================================
# 4. KLASIFIKASI SENTIMEN
# ==========================================

df["rating"] = pd.to_numeric(
    df["rating"], errors="coerce"
)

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
# 5. PREPROCESSING KATA
# ==========================================

factory = StopWordRemoverFactory()
stopwords = set(factory.get_stop_words())

stopwords.update([
    "viu", "aplikasi", "nya", "yg", "aja",
    "sih", "banget", "dong", "deh", "kok",
    "udah", "sudah", "saya", "aku", "ini", "itu"
])

teks = " ".join(
    data["komentar"].dropna().astype(str)
)

teks = teks.lower()
teks = re.sub(r"[^a-zA-Z\s]", " ", teks)

kata = teks.split()

kata_bersih = [
    k for k in kata
    if k not in stopwords and len(k) > 2
]

frekuensi = Counter(kata_bersih)

df_kata = pd.DataFrame(
    frekuensi.most_common(15),
    columns=["Kata", "Jumlah Kemunculan"]
)

# ==========================================
# 6. MENU NAVIGASI
# ==========================================

st.sidebar.markdown(
    "<h2 style='color:white;'>🎬 VIU DASHBOARD</h2>",
    unsafe_allow_html=True
)

st.sidebar.caption("Analisis Sentimen Pengguna")

st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "MENU UTAMA",
    [
        "🏠 Beranda",
        "📊 Persentase Sentimen",
        "📈 Diagram Sentimen",
        "☁️ Word Cloud",
        "🔤 Frekuensi Kata",
        "💬 Data Komentar",
        "📥 Download Hasil Analisis"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Dashboard Analisis Sentimen "
    "Komentar Pengguna Aplikasi VIU."
)

# ==========================================
# 7. HALAMAN BERANDA
# ==========================================

if menu == "🏠 Beranda":

    st.markdown("""
    <div class="hero">
        <h1>VIU SENTIMENT DASHBOARD</h1>
        <p>Dashboard Analisis Sentimen Komentar Pengguna Aplikasi VIU</p>
        <p>Visualisasi data komentar berdasarkan rating pengguna.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Ringkasan Analisis</div>',
        unsafe_allow_html=True
    )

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

    st.subheader("Selamat Datang!")

    st.write("""
    Dashboard ini digunakan untuk menganalisis sentimen
    komentar pengguna aplikasi VIU berdasarkan rating
    yang diberikan.

    Silakan pilih menu di sebelah kiri untuk melihat
    hasil analisis secara lebih lengkap.
    """)

    st.markdown("""
    **Keterangan klasifikasi:**
    - Rating 1 bintang = Sentimen Negatif
    - Rating 5 bintang = Sentimen Positif
    """)

# ==========================================
# 8. HALAMAN PERSENTASE SENTIMEN
# ==========================================

elif menu == "📊 Persentase Sentimen":

    st.title("📊 Persentase Sentimen")

    st.write(
        "Berikut merupakan persentase komentar positif "
        "dan negatif berdasarkan rating pengguna."
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Sentimen Negatif",
        f"{persen_negatif:.2f}%",
        f"{negatif:,} komentar"
    )

    c2.metric(
        "Sentimen Positif",
        f"{persen_positif:.2f}%",
        f"{positif:,} komentar"
    )

    st.markdown("---")

    st.subheader("Kesimpulan Persentase")

    if persen_negatif > persen_positif:
        st.warning(
            "Komentar negatif lebih banyak dibandingkan "
            "komentar positif."
        )

    elif persen_positif > persen_negatif:
        st.success(
            "Komentar positif lebih banyak dibandingkan "
            "komentar negatif."
        )

    else:
        st.info(
            "Jumlah komentar positif dan negatif sama."
        )

# ==========================================
# 9. HALAMAN DIAGRAM SENTIMEN
# ==========================================

elif menu == "📈 Diagram Sentimen":

    st.title("📈 Diagram Distribusi Sentimen")

    st.write(
        "Diagram berikut menunjukkan perbandingan "
        "komentar positif dan negatif."
    )

    if total > 0:

        fig, ax = plt.subplots(figsize=(7, 5))

        fig.patch.set_facecolor("#211a32")
        ax.set_facecolor("#211a32")

        ax.pie(
            [negatif, positif],
            labels=["Negatif", "Positif"],
            autopct="%1.2f%%",
            startangle=90,
            colors=["#ed5475", "#42c9a5"],
            textprops={
                "color": "white",
                "fontsize": 12
            },
            wedgeprops={
                "width": 0.42,
                "edgecolor": "#211a32"
            }
        )

        ax.text(
            0, 0,
            f"{total}\nKomentar",
            ha="center",
            va="center",
            color="white",
            fontsize=15,
            fontweight="bold"
        )

        ax.axis("equal")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning("Tidak ada data sentimen.")

# ==========================================
# 10. HALAMAN WORD CLOUD
# ==========================================

elif menu == "☁️ Word Cloud":

    st.title("☁️ Word Cloud")

    st.write(
        "Visualisasi kata-kata yang paling sering muncul "
        "dalam komentar pengguna aplikasi VIU."
    )

    if kata_bersih:

        wc = WordCloud(
            width=1200,
            height=600,
            background_color="#211a32",
            max_words=50,
            colormap="plasma",
            collocations=False
        ).generate(" ".join(kata_bersih))

        fig, ax = plt.subplots(figsize=(12, 6))

        fig.patch.set_facecolor("#211a32")

        ax.imshow(
            wc,
            interpolation="bilinear"
        )

        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

        st.info(
            "Semakin besar ukuran kata, semakin sering "
            "kata tersebut muncul dalam komentar."
        )

    else:
        st.warning("Tidak ada kata yang dapat ditampilkan.")

# ==========================================
# 11. HALAMAN FREKUENSI KATA
# ==========================================

elif menu == "🔤 Frekuensi Kata":

    st.title("🔤 Frekuensi Kata Terbanyak")

    st.write(
        "Berikut merupakan 15 kata yang paling sering "
        "muncul dalam komentar pengguna."
    )

    if not df_kata.empty:

        fig, ax = plt.subplots(figsize=(10, 6))

        fig.patch.set_facecolor("#211a32")
        ax.set_facecolor("#211a32")

        ax.barh(
            df_kata["Kata"][::-1],
            df_kata["Jumlah Kemunculan"][::-1],
            color="#a879e8"
        )

        ax.set_xlabel(
            "Jumlah Kemunculan",
            color="white"
        )

        ax.tick_params(colors="white")

        ax.spines["bottom"].set_color("#777777")
        ax.spines["left"].set_color("#777777")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Tabel Frekuensi Kata")

        st.dataframe(
            df_kata,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("Belum ada frekuensi kata.")

# ==========================================
# 12. HALAMAN DATA KOMENTAR
# ==========================================

elif menu == "💬 Data Komentar":

    st.title("💬 Data Komentar Pengguna")

    st.write(
        "Halaman ini menampilkan komentar pengguna "
        "beserta hasil klasifikasi sentimennya."
    )

    filter_sentimen = st.selectbox(
        "Filter berdasarkan sentimen",
        ["Semua", "Negatif", "Positif"]
    )

    if filter_sentimen == "Semua":
        data_tampil = data

    else:
        data_tampil = data[
            data["sentimen"] == filter_sentimen
        ]

    st.caption(
        f"Menampilkan {len(data_tampil)} komentar"
    )

    st.dataframe(
        data_tampil[["komentar", "rating", "sentimen"]],
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# 13. HALAMAN DOWNLOAD HASIL ANALISIS
# ==========================================

elif menu == "📥 Download Hasil Analisis":

    st.title("📥 Download Hasil Analisis")

    st.write("""
    Kamu dapat mengunduh hasil analisis sentimen
    dalam format Excel.
    """)

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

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
# 14. FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#a99abf; padding:15px;">
    <b>VIU SENTIMENT DASHBOARD</b><br>
    Analisis Sentimen Komentar Pengguna Aplikasi VIU<br>
    <small>Proyek Informatika Sosial</small>
</div>
""", unsafe_allow_html=True)
```
