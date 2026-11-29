# Customer Transaction Segmentation & Classification

![Program](https://img.shields.io/badge/Dicoding-Belajar_Machine_Learning_untuk_Pemula-2F81F7?style=flat-square)
![Python](https://img.shields.io/badge/Python-scikit--learn-555555?style=flat-square&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-555555?style=flat-square&logo=jupyter&logoColor=white)

Segmentasi nasabah bank berdasarkan pola transaksi dengan K-Means, lalu klasifikasi segmen tersebut dengan model supervised. Model terbaik (Random Forest hasil tuning) mencapai akurasi **0,99** pada data uji.

| | |
|---|---|
| **Program** | Dicoding — Belajar Machine Learning untuk Pemula (BMLP) |
| **Jenis** | Individu |
| **Tautan** | — |

## Ringkasan

Proyek ini terdiri dari dua notebook yang saling terhubung. Notebook pertama mengelompokkan transaksi nasabah tanpa label (*unsupervised learning*). Hasil klasternya kemudian dipakai sebagai label `Target` untuk melatih model klasifikasi di notebook kedua (*supervised learning*).

**Pertanyaan / tujuan analisis:**

1. Segmen nasabah apa saja yang terbentuk dari pola transaksi, demografi, dan saldo rekening?
2. Seberapa akurat model klasifikasi dapat memprediksi segmen nasabah baru?

## Dataset

| | |
|---|---|
| **Sumber** | Dataset transaksi bank dari Dicoding (dimuat langsung dari URL di notebook) |
| **Cakupan** | 2.512 transaksi; 1.945 baris tersisa setelah pembersihan |
| **Fitur utama** | `TransactionAmount`, `TransactionType`, `Location`, `Channel`, `CustomerAge`, `CustomerOccupation`, `TransactionDuration`, `LoginAttempts`, `AccountBalance` |

## Struktur Repositori

```text
.
├── [Clustering]_Submission_Akhir_BMLP_Gabriel_Jel_Blessly.ipynb   # Notebook clustering (K-Means & PCA)
├── [Klasifikasi]_Submission_Akhir_BMLP_Gabriel_Jel_Blessly.ipynb  # Notebook klasifikasi
├── data_clustering.csv                       # Data hasil preprocessing + label Target
├── data_clustering_inverse.csv               # Data klaster dalam skala nilai asli
├── model_clustering.h5                       # Model K-Means
├── PCA_model_clustering.h5                   # Model K-Means pada 2 komponen PCA
├── decision_tree_model.h5                    # Model Decision Tree (baseline)
├── explore__NAMA ALGORITMA-MU__classification.h5  # Model eksplorasi (Random Forest)
├── tuning_classification.h5                  # Model Random Forest hasil tuning
├── requirements.txt
├── .gitignore
└── README.md
```

## Metodologi

**Clustering**

1. **Pembersihan data**: menghapus nilai kosong dan duplikat, serta membuang kolom ID, alamat, dan tanggal.
2. **Preprocessing**: *label encoding* fitur kategorikal, penghapusan outlier dengan metode IQR, standardisasi dengan `StandardScaler`, dan *binning* usia menjadi `AgeGroup` (Rendah, Sedang, Tinggi).
3. **Pemodelan**: menentukan jumlah klaster dengan `KElbowVisualizer` (metrik silhouette), lalu melatih K-Means dengan 3 klaster. Model kedua dilatih pada data hasil reduksi PCA 2 komponen.
4. **Interpretasi**: mengembalikan data ke skala asli (*inverse transform*) dan menyusun profil tiap klaster.

**Klasifikasi**

1. **Data splitting**: 80% data latih (1.556 baris) dan 20% data uji (389 baris) dengan stratifikasi label.
2. **Baseline**: Decision Tree.
3. **Eksplorasi**: Random Forest.
4. **Hyperparameter tuning**: `GridSearchCV` (5-fold) pada Random Forest untuk `max_depth`, `min_samples_split`, dan `n_estimators`.

## Hasil Utama

**Clustering:** K-Means dengan 3 klaster menghasilkan *silhouette score* **0,496**.

| Profil klaster (skala asli) | Klaster 0 | Klaster 1 | Klaster 2 |
|---|---|---|---|
| Rata-rata nilai transaksi | 254,56 | 258,21 | 257,29 |
| Rata-rata usia | 44,8 | 43,9 | 45,4 |
| Rata-rata durasi transaksi (detik) | 119,7 | 117,3 | 120,7 |
| Rata-rata saldo rekening | 5.001,21 | 5.109,80 | 5.170,92 |
| Pekerjaan dominan | Student | Student | Engineer |
| Kelompok usia dominan | Rendah | Rendah | Sedang |

Rata-rata fitur numerik antarklaster relatif mirip, sehingga pembeda utama klaster ada pada fitur kategorikal seperti pekerjaan dan kelompok usia.

**Klasifikasi (data uji, 389 baris):**

| Model | Akurasi | F1-score (macro) |
|---|---|---|
| Decision Tree (baseline) | 0,96 | 0,95 |
| Random Forest | 0,99 | 0,99 |
| Random Forest + GridSearchCV | **0,99** | **0,99** |

## Cara Menjalankan

```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1   |   Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Jalankan notebook clustering terlebih dahulu hingga menghasilkan `data_clustering.csv`, lalu jalankan notebook klasifikasi.

## Teknologi

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/%F0%9F%93%88%20Matplotlib-11557C?style=for-the-badge)
![seaborn](https://img.shields.io/badge/%F0%9F%8C%8A%20seaborn-4C72B0?style=for-the-badge)
![Yellowbrick](https://img.shields.io/badge/%F0%9F%A7%B1%20Yellowbrick-C9A227?style=for-the-badge)
![joblib](https://img.shields.io/badge/%F0%9F%92%BE%20joblib-6C757D?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

## Penulis

**Gabriel Jel Blessly Aipassa** — [GitHub @BlesslyA](https://github.com/BlesslyA)
