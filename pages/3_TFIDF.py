import streamlit as st
import joblib
import pandas as pd

# =========================
# JUDUL DI TENGAH
# =========================
st.markdown(
    "<h1 style='text-align: center;'>Pembobotan TF-IDF</h1>",
    unsafe_allow_html=True
)

st.write("""
**TF-IDF (Term Frequency – Inverse Document Frequency)** merupakan metode
pembobotan kata yang digunakan untuk mengubah data teks menjadi bentuk numerik.

TF-IDF bekerja dengan cara:

- **Term Frequency (TF)** → Menghitung seberapa sering suatu kata muncul dalam dokumen  
- **Inverse Document Frequency (IDF)** → Mengurangi bobot kata yang terlalu sering muncul di seluruh dokumen  

Metode ini membantu model dalam mengidentifikasi kata-kata yang paling
berpengaruh dalam menentukan sentimen.
""")

st.divider()

tfidf = joblib.load("tfidf.pkl")

fitur = tfidf.get_feature_names_out()

st.write("Jumlah Total Fitur TF-IDF:", len(fitur))

st.subheader("Daftar Seluruh Fitur TF-IDF")

df_fitur = pd.DataFrame(fitur, columns=["Fitur"])

st.dataframe(df_fitur, height=400, use_container_width=True)