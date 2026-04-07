import streamlit as st
import pandas as pd

st.markdown(
    "<h1 style='text-align: center;'>Tahap Preprocessing</h1>",
    unsafe_allow_html=True
)

st.write("""
Pada tahap ini dilakukan proses pembersihan dan normalisasi teks
untuk meningkatkan kualitas data sebelum masuk ke tahap pembobotan dan pemodelan.

Tahapan preprocessing yang dilakukan meliputi:

1. **Case Folding** – Mengubah seluruh huruf menjadi huruf kecil  
2. **Cleaning** – Menghapus tanda baca, angka, emoji, dan karakter tidak perlu  
3. **Tokenizing** – Memecah kalimat menjadi kata-kata  
4. **Normalized** – Mengubah kata tidak baku menjadi kata baku  
5. **Stopword Removal** – Menghapus kata yang tidak memiliki makna penting  
6. **Stemming** – Mengubah kata menjadi bentuk dasar  
""")

st.divider()

df = pd.read_csv("Dataset/ulasan_halodoc_prepocessing.csv")

if "Label_Spam" in df.columns:
    df["Label_Spam"] = df["Label_Spam"].map({True: "Spam", False: "Bukan Spam"})

if "Label_Bot" in df.columns:
    df["Label_Bot"] = df["Label_Bot"].map({True: "Bot", False: "Bukan Bot"})

if "Spam_Pendek" in df.columns:
    df["Spam_Pendek"] = df["Spam_Pendek"].map({True: "Ya", False: "Tidak"})

if "Spam_EmojiSimbol" in df.columns:
    df["Spam_EmojiSimbol"] = df["Spam_EmojiSimbol"].map({True: "Ya", False: "Tidak"})

if "Spam_Duplikat" in df.columns:
    df["Spam_Duplikat"] = df["Spam_Duplikat"].map({ True: "Ya", False: "Tidak"})

if "Bot_Username" in df.columns:
    df["Bot_Username"] = df["Bot_Username"].map({ True: "Ya", False: "Tidak"})

st.write("Jumlah Data Setelah Preprocessing:", df.shape[0])
st.write("Jumlah Kolom:", df.shape[1])

st.subheader("Tampilan Data Hasil Preprocessing")

st.dataframe(df, height=350, use_container_width=True)