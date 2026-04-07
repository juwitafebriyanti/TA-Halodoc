import streamlit as st
import pandas as pd

st.markdown(
    "<h1 style='text-align: center;'>Data Awal</h1>",
    unsafe_allow_html=True
)

st.write("""
Dataset yang digunakan merupakan data ulasan pengguna aplikasi **Halodoc**
yang diambil dari **Google Play Store** dengan rentang waktu:

📅 01 September 2024 – 30 September 2025
""")

st.divider()

df = pd.read_csv("Dataset/ulasan_halodoc.csv")

st.write("Jumlah Data:", df.shape[0])
st.write("Jumlah Kolom:", df.shape[1])

st.subheader("Tampilan Dataset")
st.dataframe(df, height=350, use_container_width=True)