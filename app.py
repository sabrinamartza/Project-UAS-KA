import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy.stats import pointbiserialr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Prediksi Penerima Beasiswa", page_icon="🎓", layout="wide")
sns.set_style("whitegrid")

TARGET = "Scholarship holder"
EXPORT = "export"
NAMA_KELAS = ["Bukan penerima", "Penerima"]
RANDOM_STATE = 42


# ---------- Muat data ----------
@st.cache_data
def muat():
    data = pd.read_csv(f"{EXPORT}/data_beasiswa.csv")
    korelasi = pd.read_csv(f"{EXPORT}/korelasi.csv")
    banding = pd.read_csv(f"{EXPORT}/perbandingan_model.csv")
    pengaruh = pd.read_csv(f"{EXPORT}/pengaruh_fitur.csv", index_col=0)
    return data, korelasi, banding, pengaruh


@st.cache_resource
def latih_rf(data):
    """Latih ulang Random Forest (parameter terbaik dari tuning) pada data latih 80%."""
    fitur = [c for c in data.columns if c != TARGET]
    X, y = data[fitur], data[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    numerik = ["Age at enrollment", "Application order"]
    nominal = [c for c in fitur if c not in numerik + ["Gender"]]
    prep = ColumnTransformer([
        ("num", StandardScaler(), numerik),
        ("cat", OneHotEncoder(handle_unknown="ignore"), nominal),
    ], remainder="passthrough")
    model = Pipeline([
        ("prep", prep),
        ("model", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=10, max_features=0.5, max_depth=12,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    prob = model.predict_proba(X_te)[:, 1]
    return pred, prob, y_te


data, korelasi, banding, pengaruh = muat()

# ---------- Sidebar ----------
st.sidebar.title("🎓 Prediksi Penerima Beasiswa")
halaman = st.sidebar.radio("Menu", [
    "Ringkasan", "Eksplorasi Data", "Korelasi", "Performa Model", "Pengaruh Fitur", "Tentang"])
st.sidebar.caption("Proyek UAS Kecerdasan Artifisial\nS1 Sains Data, UNESA")

# ---------- Ringkasan ----------
if halaman == "Ringkasan":
    st.title("Klasifikasi Status Penerima Beasiswa Mahasiswa")
    st.write("Seberapa jauh karakteristik demografis dan latar belakang keluarga mahasiswa "
             "dapat memprediksi status penerima beasiswa? Dashboard ini merangkum eksplorasi "
             "data, korelasi, perbandingan model *Machine Learning*, dan faktor yang paling berpengaruh.")
    n = len(data)
    n_pen = int(data[TARGET].sum())
    terbaik = banding.sort_values("ROC-AUC", ascending=False).iloc[0]
    c = st.columns(4)
    c[0].metric("Jumlah mahasiswa", f"{n:,}".replace(",", "."))
    c[1].metric("Penerima beasiswa", f"{n_pen:,}".replace(",", "."), f"{n_pen / n * 100:.1f}%")
    c[2].metric("Fitur dipakai", data.shape[1] - 1)
    c[3].metric("ROC-AUC tertinggi", f"{terbaik['ROC-AUC']:.3f}", terbaik["Model"], delta_color="off")
    st.info("Hasil utama: model hanya mampu memprediksi pada tingkat **sedang** "
            "(ROC-AUC sekitar 0,70–0,75). Tidak ada satu fitur yang menentukan status beasiswa sendirian.")

# ---------- Eksplorasi ----------
elif halaman == "Eksplorasi Data":
    st.header("Eksplorasi Data")
    st.subheader("Distribusi penerima beasiswa")
    cnt = data[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar(NAMA_KELAS, cnt.values, color=["#4C78A8", "#F58518"])
    for i, v in enumerate(cnt.values):
        ax.text(i, v, f"{v} ({v / len(data) * 100:.1f}%)", ha="center", va="bottom")
    ax.set_ylabel("Jumlah mahasiswa")
    st.pyplot(fig)
    st.caption("Rasio sekitar 3:1, sehingga data tidak seimbang.")

    st.subheader("Usia saat mendaftar")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.histplot(data=data, x="Age at enrollment", hue=data[TARGET].map(dict(enumerate(NAMA_KELAS))),
                 bins=30, multiple="stack", ax=ax)
    ax.set_xlabel("Usia saat mendaftar")
    st.pyplot(fig)
    st.caption("Penerima beasiswa hampir seluruhnya berusia muda; non-penerima lebih beragam.")

    st.subheader("Persentase penerima per kelompok")
    kat = [c for c in data.columns if c not in (TARGET, "Age at enrollment")]
    col = st.selectbox("Pilih fitur", kat, index=kat.index("Gender") if "Gender" in kat else 0)
    min_n = st.slider("Minimal jumlah mahasiswa per kelompok", 1, 200, 30)
    ring = data.groupby(col)[TARGET].agg(jumlah="count", persen=lambda x: x.mean() * 100)
    ring = ring[ring["jumlah"] >= min_n].sort_values("persen")
    if ring.empty:
        st.warning("Tidak ada kelompok yang memenuhi batas minimal.")
    else:
        fig, ax = plt.subplots(figsize=(7, max(2.5, 0.4 * len(ring))))
        ax.barh(ring.index.astype(str), ring["persen"], color="#4C78A8")
        ax.set_xlabel("% penerima beasiswa")
        ax.set_ylabel(f"Kode {col}")
        st.pyplot(fig)
        st.dataframe(ring.round(1).rename(columns={"jumlah": "Jumlah mahasiswa", "persen": "% penerima"}))
    st.caption("Nilai pada kolom kategorikal berupa kode, bukan teks asli. "
               "Kelompok kecil memiliki persentase yang kurang stabil.")

# ---------- Korelasi ----------
elif halaman == "Korelasi":
    st.header("Statistik Korelasi dengan Status Beasiswa")
    k = korelasi.sort_values("Cramers_V")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(k["Fitur"], k["Cramers_V"], color="#4C78A8")
    ax.set_xlabel("Cramér's V (0 = tidak ada hubungan, 1 = sangat kuat)")
    st.pyplot(fig)
    r, p = pointbiserialr(data[TARGET], data["Age at enrollment"])
    st.write(f"**Usia saat mendaftar:** korelasi point-biserial r = {r:.3f} (p = {p:.2g}). "
             "Makin tua usia saat mendaftar, makin kecil peluang menjadi penerima beasiswa.")
    st.dataframe(korelasi.round(4), use_container_width=True)
    st.caption("Seluruh nilai Cramér's V berada di bawah 0,3 (lemah hingga sedang). "
               "Korelasi menunjukkan hubungan, bukan sebab-akibat.")

# ---------- Performa Model ----------
elif halaman == "Performa Model":
    st.header("Perbandingan Model")
    st.write("Metrik precision, recall, dan F1 dihitung untuk kelas **penerima beasiswa**.")
    st.dataframe(banding, use_container_width=True)
    metrik = st.multiselect("Metrik yang ditampilkan", ["F1", "ROC-AUC", "Recall", "Precision", "Accuracy"],
                            default=["F1", "ROC-AUC"])
    if metrik:
        fig, ax = plt.subplots(figsize=(8, 4))
        banding.set_index("Model")[metrik].plot.bar(ax=ax)
        ax.set_ylim(0, 1)
        plt.xticks(rotation=30, ha="right")
        st.pyplot(fig)
    st.caption("Akurasi tidak dijadikan ukuran utama karena data tidak seimbang.")

    st.subheader("Random Forest (hasil tuning): confusion matrix")
    with st.spinner("Melatih model..."):
        pred, prob, y_te = latih_rf(data)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_te, pred), display_labels=NAMA_KELAS).plot(
        ax=ax, cmap="Blues", colorbar=False)
    st.pyplot(fig)
    st.text(classification_report(y_te, pred, target_names=NAMA_KELAS))
    st.caption(f"ROC-AUC = {roc_auc_score(y_te, prob):.3f}. Model dilatih ulang pada dashboard ini, "
               "sehingga angkanya dapat berbeda tipis dari tabel di notebook.")

# ---------- Pengaruh Fitur ----------
elif halaman == "Pengaruh Fitur":
    st.header("Pengaruh Fitur (Permutation Importance)")
    st.write("Nilai menunjukkan seberapa turun ROC-AUC ketika sebuah fitur diacak. "
             "Makin besar, makin berpengaruh bagi model.")
    model_pilih = st.multiselect("Model", list(pengaruh.columns), default=list(pengaruh.columns))
    if model_pilih:
        urut = pengaruh[model_pilih].mean(axis=1).sort_values()
        fig, ax = plt.subplots(figsize=(8, 5.5))
        pengaruh.loc[urut.index, model_pilih].plot.barh(ax=ax)
        ax.set_xlabel("Penurunan ROC-AUC")
        st.pyplot(fig)
    st.dataframe(pengaruh.round(4), use_container_width=True)
    st.caption("Usia, pekerjaan ayah, dan pekerjaan ibu paling konsisten berpengaruh. "
               "Seluruh pengaruh tergolong kecil dan hanya menunjukkan pola, bukan sebab-akibat.")

# ---------- Tentang ----------
else:
    st.header("Tentang Proyek")
    st.markdown("""
**Dataset:** *Predict Students' Dropout and Academic Success* (Kaggle), 4.424 mahasiswa.
**Target:** `Scholarship holder` (1 = penerima, 0 = bukan penerima).
**Fitur:** gender, usia saat mendaftar, kewarganegaraan, status pernikahan, pendidikan dan pekerjaan orang tua,
kualifikasi sebelumnya, jalur pendaftaran, urutan pilihan, dan program studi.
Fitur nilai semester dan finansial tidak dipakai agar tidak terjadi kebocoran informasi.

**Metode:** Decision Tree (baseline), Random Forest, dan MLP; *hyperparameter tuning* dengan
Randomized Search dan Stratified 5-Fold Cross Validation; evaluasi dengan F1, Recall, Precision, dan ROC-AUC.

**Keterbatasan:** data berasal dari satu institusi, kolom berupa kode, dan hasil menunjukkan pola, bukan sebab-akibat.
""")
    st.markdown("**Tim:** Sabrina Martza Aulia, Lady Puspa Khansa Yuasa, Ghita Natasha Putri — S1 Sains Data, UNESA")
