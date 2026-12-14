import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import re

from collections import Counter
from wordcloud import WordCloud
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from io import BytesIO

# Konfigurasi halaman
st.set_page_config(
    page_title="Analisis Sentimen VIU",
    page_icon="🎬",
    layout="wide"
)

# Judul
st.title("🎬 Dashboard Analisis Sentimen VIU")
st.write("Analisis komentar pengguna aplikasi Viu")

# Membaca data
df = pd.read_excel("data_viu.xlsx")

# Klasifikasi sentimen
df["sentimen"] = df["rating"].apply(
    lambda x: "Negatif" if x == 1 else
    "Positif" if x == 5 else "Tidak Diketahui"
)

# Mengambil data bintang 1 dan 5
data = df[df["rating"].isin([1, 5])].copy()

# Menghitung jumlah
total = len(data)
negatif = (data["sentimen"] == "Negatif").sum()
positif = (data["sentimen"] == "Positif").sum()

persen_negatif = negatif / total * 100 if total else 0
persen_positif = positif / total * 100 if total else 0

# Tampilan ringkasan
st.subheader("Ringkasan Data")

c1, c2, c3 = st.columns(3)

c1.metric("Total Komentar", total)
c2.metric("Komentar Negatif", negatif)
c3.metric("Komentar Positif", positif)

c4, c5 = st.columns(2)

c4.metric("Persentase Negatif", f"{persen_negatif:.2f}%")
c5.metric("Persentase Positif", f"{persen_positif:.2f}%")

st.divider()

# Diagram sentimen
st.subheader("📊 Diagram Sentimen")

fig, ax = plt.subplots(figsize=(6, 5))

ax.pie(
    [negatif, positif],
    labels=["Negatif", "Positif"],
    autopct="%1.2f%%",
    colors=["#e74c3c", "#2ecc71"],
    startangle=90
)

ax.axis("equal")
st.pyplot(fig)
plt.close(fig)

st.divider()

# Preprocessing komentar
st.subheader("☁️ Word Cloud")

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

if kata_bersih:
    wc = WordCloud(
        width=1200,
        height=600,
        background_color="white",
        max_words=50,
        collocations=False
    ).generate(" ".join(kata_bersih))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)
else:
    st.info("Tidak ada kata yang dapat ditampilkan.")

st.divider()

# Frekuensi kata
st.subheader("📈 Frekuensi Kata")

frekuensi = Counter(kata_bersih)

df_kata = pd.DataFrame(
    frekuensi.most_common(15),
    columns=["Kata", "Jumlah Kemunculan"]
)

if not df_kata.empty:
    st.bar_chart(
        df_kata.set_index("Kata")
    )
    st.dataframe(df_kata, use_container_width=True)

st.divider()

# Data komentar
st.subheader("💬 Data Komentar Pengguna")

st.dataframe(
    data[["komentar", "rating", "sentimen"]],
    use_container_width=True
)

# Download hasil
st.subheader("📥 Unduh Hasil Analisis")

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
    label="Download Hasil Analisis Excel",
    data=output.getvalue(),
    file_name="Hasil_Analisis_VIU.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

st.caption("Dashboard Analisis Sentimen Aplikasi VIU")
