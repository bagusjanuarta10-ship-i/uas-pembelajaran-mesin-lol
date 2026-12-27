# Prediksi Kemenangan Pertandingan League of Legends (10 Menit Awal)

Proyek UAS Pembelajaran Mesin — lanjutan dari proyek UTS.
- **Nama:** I Komang Bagus Januarta
- **NIM:** 2413231021
- **Program Studi:** S1 Informatika, Fakultas Sains dan Teknologi, UHN I Gusti Bagus Sugriwa Denpasar

## 1. Deskripsi Singkat
Proyek ini bertujuan memprediksi kemenangan tim Biru (`blueWins`: 1 = Menang, 0 = Kalah) berdasarkan statistik pertandingan *League of Legends* tier Diamond pada 10 menit pertama. Model utama yang digunakan adalah **Logistic Regression**, dibandingkan dengan **Random Forest** sebagai *ensemble learning (bagging)*.

## 2. Dataset
- **Nama Dataset:** League of Legends Diamond Ranked Games (10 min)
- **Sumber:** [Kaggle - League of Legends Diamond Ranked Games (10 min)](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-diamond-ranked-games-10-min)
- **Ukuran:** 9.879 baris, 40 kolom awal (38 fitur numerik setelah menghapus `gameId` dan target `blueWins`).
- **Lokasi file:** `data/high_diamond_ranked_10min.csv`

## 3. Konfigurasi & Reproducibility
- **Random Seed:** `42`
- **Pembagian Data:** 80% Train (7.903 baris) dan 20% Test (1.976 baris) dengan `stratify=y`
- **Preprocessing:** `StandardScaler` di-*fit* hanya pada data *train* untuk mencegah *data leakage*
- **Parameter Model:**
  - `LogisticRegression(random_state=42, max_iter=1000)`
  - `RandomForestClassifier(n_estimators=100, random_state=42)`

## 4. Struktur Folder
  ```teks
UAS_PEMBELAJARAN_MESIN_LOL/
├── data/
│   └── high_diamond_ranked_10min.csv
├── models/
│   ├── logistic_regression_lol.joblib
│   └── scaler_lol.joblib
├── outputs/
│   ├── confusion_matrix_lr.png
│   ├── perbandingan_model.png
│   └── fitur_utama_lr.png
├── 2413231021_I Komang Bagus Januarta_ProjectUAS_PM.pptx
├── train_eval.py
├── requirements.txt
└── README.md
   ```
## 5. Cara Menjalankan
1. Instal dependensi yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```
   *(Di Windows jika perintah `pip` tidak terbaca, gunakan `py -m pip install -r requirements.txt`)*

2. Jalankan skrip pelatihan dan evaluasi:
   ```bash
   python train_eval.py
   ```
   *(atau `py train_eval.py`)*

3. Hasil evaluasi dan 3 contoh prediksi akan tampil di terminal. Model tersimpan di folder `models/` dan grafik *Confusion Matrix* tersimpan di folder `outputs/`.

## 6. Ringkasan Hasil Evaluasi (Data Test)
| Metrik | Logistic Regression (Utama) | Random Forest (Pembanding) |
| :--- | :---: | :---: |
| Accuracy | 71,61% | 71,76% |
| Precision | 71,23% | 72,20% |
| Recall | 72,31% | 70,59% |
| **F1-Score (Metrik Utama)** | **71,77%** | **71,38%** |
