# Analisis Performa Siswa dengan Streamlit

Aplikasi sederhana untuk EDA, evaluasi model machine learning, dan prediksi nilai akhir `G3` dari dataset Student Performance UCI. Tersedia dua varian: Matematika (`student-mat.csv`) dan Bahasa Portugis (`student-por.csv`).

## Fitur

- Ringkasan data, pemeriksaan nilai kosong/duplikat, pratinjau tabel, distribusi nilai, serta analisis korelasi.
- Model regresi Random Forest dengan preprocessing kategori otomatis (one-hot encoding).
- Evaluasi pada data uji 20% dengan MAE, RMSE, dan R².
- Formulir interaktif untuk memperkirakan nilai akhir siswa.

Alur ini mengikuti tahapan proyek machine learning: memahami data (EDA), menyiapkan fitur, melatih model, mengukur metrik, lalu menyediakan antarmuka web. Model dilatih saat aplikasi berjalan dan dicache; tidak ada berkas model terpisah.

## Menjalankan secara lokal

Python 3.10 atau lebih baru direkomendasikan.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Buka alamat lokal yang dicetak Streamlit, biasanya `http://localhost:8501`.

## Deploy gratis ke Streamlit Community Cloud

1. Unggah/push seluruh berkas proyek ini ke repository GitHub.
2. Masuk ke [share.streamlit.io](https://share.streamlit.io/) dan hubungkan akun GitHub.
3. Pilih **Create app**, repository proyek ini, branch `main`, dan file utama `app.py`.
4. Pilih **Deploy**. Community Cloud memasang dependensi dari `requirements.txt` dan memberikan URL aplikasi.

## Dataset dan referensi

Data disediakan oleh UCI Machine Learning Repository:

- Cortez, P., Silva, A., et al. (2008). *Using data mining to predict secondary school student performance*. [DOI: 10.1016/j.dss.2008.03.001](https://doi.org/10.1016/j.dss.2008.03.001).
- [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance).

File CSV menggunakan pemisah titik koma sesuai distribusi dataset. Fitur mencakup demografi, kebiasaan, serta nilai periode sebelumnya (`G1`, `G2`); target prediksi adalah nilai akhir (`G3`). Nilai `G1`/`G2` adalah input model, sehingga aplikasi mengasumsikan nilai periode sebelumnya telah tersedia.
