import streamlit as st
import joblib
import pandas as pd
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns

st.markdown("<h1 style='text-align: center;'>Model SVM + Information Gain</h1>", unsafe_allow_html=True)

evaluasi_ig = joblib.load("evaluasi_svm_ig.pkl")

cm = evaluasi_ig["confusion_matrix"]
report = evaluasi_ig["classification_report"]
labels = evaluasi_ig["labels"]

st.subheader("Kernel SVM dan Parameter Terbaik")

st.write(f"""
Kernel : **{evaluasi_ig['kernel']}**  
C : **{evaluasi_ig['C']}**  
Gamma : **{evaluasi_ig['gamma']}**  
Persentase IG : **{evaluasi_ig['persentase_ig']}%**  
Jumlah Fitur : **{evaluasi_ig['jumlah_fitur']}**  

Akurasi : **{evaluasi_ig['accuracy']*100:.2f}%**
""")

st.subheader("Classification Report")

st.write("""
Classification Report menunjukkan nilai precision, recall, dan f1-score
pada setiap kelas sentimen.
""")

report_dict = evaluasi_ig["classification_report"]

report_df = pd.DataFrame(report_dict).transpose()
report_df = report_df.round(2)
if "support" in report_df.columns:
    report_df["support"] = report_df["support"].astype(int)

st.dataframe(report_df)

st.subheader("Confusion Matrix")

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