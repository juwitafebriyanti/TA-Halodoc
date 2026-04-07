import streamlit as st

st.set_page_config(page_title="Analisis Sentimen Halodoc", layout="wide")

st.markdown("<h1 style='text-align: center;'>ANALISIS SENTIMEN ULASAN PENGGUNA HALODOC MENGGUNAKAN SUPPORT VECTOR MACHINE DENGAN SELEKSI FITUR INFORMATION GAIN</h1>", unsafe_allow_html=True)

st.markdown("---")

st.markdown("""
Selamat datang pada aplikasi hasil klasifikasi sentimen ulasan pengguna aplikasi Halodoc.  
Aplikasi ini dibuat untuk menganalisis apakah ulasan pengguna termasuk ke dalam
kategori **positif**, **netral**, atau **negatif** menggunakan metode machine learning.

Model yang digunakan dalam penelitian ini adalah Support Vector Machine (SVM)
dengan seleksi fitur Information Gain untuk menguji pengaruh seleksi fitur terhadap performa klasifikasi.
""")

st.markdown("---")

st.info("Silakan pilih menu di sidebar untuk melihat tahapan proses analisis secara lengkap.")