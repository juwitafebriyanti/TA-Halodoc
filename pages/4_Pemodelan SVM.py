import streamlit as st
import joblib
import pandas as pd
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns

st.markdown("<h1 style='text-align: center;'>Uji Model SVM</h1>", unsafe_allow_html=True)

hasil = joblib.load("hasil_akurasi.pkl")
evaluasi = joblib.load("evaluasi_svm.pkl")

cm = evaluasi["confusion_matrix"]
report = evaluasi["classification_report"]
labels = evaluasi["labels"]

st.subheader("Akurasi dan Parameter Terbaik Tiap Kernel")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### Linear")
    st.write(f"""
    C terbaik : {hasil['linear']['C']}  
    Akurasi : {hasil['linear']['akurasi']*100:.2f}%
    """)

with col2:
    st.markdown("### Polynomial")
    st.write(f"""
    C : {hasil['poly']['C']}  
    gamma : {hasil['poly']['gamma']}  
    degree : {hasil['poly']['degree']}  

    Akurasi : {hasil['poly']['akurasi']*100:.2f}%
    """)

with col3:
    st.markdown("### RBF")
    st.write(f"""
    C : {hasil['rbf']['C']}  
    gamma : {hasil['rbf']['gamma']}  

    Akurasi : {hasil['rbf']['akurasi']*100:.2f}%
    """)

# Kernel terbaik otomatis
kernel_terbaik = max(
    ["linear", "poly", "rbf"],
    key=lambda k: hasil[k]["akurasi"]
)

st.success(
    f"Kernel terbaik adalah **{kernel_terbaik.upper()}** "
    f"dengan akurasi {hasil[kernel_terbaik]['akurasi']*100:.2f}%"
)

st.subheader("Classification Report")

st.write("""
Classification Report digunakan untuk mengevaluasi performa model
berdasarkan nilai precision, recall, dan f1-score pada setiap kelas.
""")

report_dict = evaluasi["classification_report"]

report_df = pd.DataFrame(report_dict).transpose()
report_df = report_df.round(2)
if "support" in report_df.columns:
    report_df["support"] = report_df["support"].astype(int)

st.dataframe(report_df)

st.subheader("📈 Confusion Matrix")

st.write("""
Confusion Matrix menunjukkan jumlah prediksi benar dan salah
pada masing-masing kelas. 
""")

fig, ax = plt.subplots(figsize=(6,5))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

st.pyplot(fig)