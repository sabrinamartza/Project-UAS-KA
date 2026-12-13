# Project-UAS-KA
# Klasifikasi Status Penerima Beasiswa Mahasiswa dengan Machine Learning

Proyek UAS Kecerdasan Artifisial, S1 Sains Data, Universitas Negeri Surabaya.

**Tim:** Sabrina Martza Aulia (25031554194), Lady Puspa Khansa Yuasa (25031554173), Ghita Natasha Putri (25031554023)

## Ringkasan
Seberapa jauh karakteristik demografis dan latar belakang keluarga mahasiswa dapat memprediksi status penerima beasiswa? Proyek ini membandingkan Decision Tree, Random Forest, dan MLP pada 4.424 mahasiswa.

## Dashboard
(tempel link Streamlit di sini)

## Isi repositori
- `Project_KA_beasiswa.ipynb`: notebook analisis (EDA, korelasi, model, tuning, pengaruh fitur)
- `app.py` dan `requirements.txt`: dashboard Streamlit
- `export/`: data dan tabel hasil yang dibaca dashboard

## Dataset
*Predict Students' Dropout and Academic Success* (Kaggle). Unduh `dataset.csv` dari Kaggle untuk menjalankan notebook.

## Hasil utama (data uji, setelah tuning)
| Model | F1 | ROC-AUC |
|---|---|---|
| Decision Tree | 0,495 | 0,706 |
| Random Forest | 0,532 | 0,752 |
| MLP | 0,532 | 0,750 |

Fitur demografis dan latar belakang keluarga hanya memprediksi status beasiswa pada tingkat sedang. Hasil menunjukkan pola, bukan sebab-akibat.

## Menjalankan dashboard
    pip install -r requirements.txt
    streamlit run app.py
