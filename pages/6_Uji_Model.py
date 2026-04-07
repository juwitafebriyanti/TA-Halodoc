import streamlit as st
import joblib
import pandas as pd
import re
import string

tfidf = joblib.load("tfidf.pkl")
model_svm = joblib.load("svm_rbf.pkl")
model_svm_ig = joblib.load("svm_ig.pkl")
best_features = joblib.load("selected_features.pkl")

st.markdown("<h1 style='text-align: center;'>Uji Model Sentimen</h1>", unsafe_allow_html=True)

st.write("""
Masukkan ulasan baru untuk diprediksi sentimennya menggunakan 
model Support Vector Machine (SVM).
""")

ulasan = st.text_area("Masukkan Ulasan")

metode = st.selectbox(
    "Pilih Metode",
    ["SVM RBF", "SVM + Information Gain"]
)

def preprocessing(teks):
    teks = teks.lower()
    teks = re.sub(r"http\S+", "", teks)
    teks = re.sub(r"\d+", "", teks)
    teks = teks.translate(str.maketrans("", "", string.punctuation))
    teks = teks.strip()
    return teks

if st.button("Prediksi"):

    if ulasan.strip() == "":
        st.warning("Masukkan ulasan terlebih dahulu.")
    else:
        # Preprocessing
        ulasan_clean = preprocessing(ulasan)

        # TF-IDF transform
        ulasan_tfidf = tfidf.transform([ulasan_clean])

        # Ubah ke DataFrame supaya sama dengan training
        ulasan_df = pd.DataFrame(
            ulasan_tfidf.toarray(),
            columns=tfidf.get_feature_names_out()
        )

        # Jika pakai IG → seleksi fitur dulu
        if metode == "SVM + Information Gain":
            ulasan_df = ulasan_df.iloc[:, best_features]
            model = model_svm_ig
        else:
            model = model_svm

        hasil = model.predict(ulasan_df)[0]

        st.success(f"Hasil Prediksi Sentimen: **{hasil.upper()}**")
