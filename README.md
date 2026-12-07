# Unsupervised Learning — Praktikum Clustering

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/Topic-Unsupervised%20Learning-blue" alt="Unsupervised Learning">
</p>

Repository ini berisi praktikum **Unsupervised Learning** menggunakan dataset Iris. Notebook membahas tahapan persiapan data, standardisasi, reduksi dimensi dengan Principal Component Analysis (PCA), serta penerapan dan perbandingan beberapa metode clustering: K-Means, Agglomerative Clustering, dan Gaussian Mixture Model (GMM).

Project ini dibuat sebagai latihan untuk memahami bagaimana data dapat dikelompokkan berdasarkan kemiripan karakteristik tanpa menggunakan label kelas sebagai target selama proses clustering.

## 📑 Daftar Isi

- [Tujuan Praktikum](#-tujuan-praktikum)
- [Struktur Repository](#-struktur-repository)
- [Dataset](#-dataset)
- [Alur Analisis](#-alur-analisis)
- [Metode yang Digunakan](#-metode-yang-digunakan)
- [Hasil dan Pembahasan](#-hasil-dan-pembahasan)
- [Cara Menjalankan Notebook](#-cara-menjalankan-notebook)
- [Library yang Digunakan](#-library-yang-digunakan)
- [Catatan dan Keterbatasan](#-catatan-dan-keterbatasan)
- [Author](#-author)

## 🎯 Tujuan Praktikum

Praktikum ini memiliki beberapa tujuan utama:

1. Memahami konsep dasar unsupervised learning dan clustering.
2. Menyiapkan data numerik sebelum proses pengelompokan.
3. Memahami fungsi StandardScaler untuk menyamakan skala fitur.
4. Menggunakan PCA untuk merangkum informasi data ke dalam dimensi yang lebih sedikit.
5. Menerapkan K-Means, Agglomerative Clustering, dan Gaussian Mixture Model.
6. Mengevaluasi hasil clustering menggunakan Inertia dan Silhouette Score.
7. Membandingkan hasil dari beberapa pendekatan clustering dan memahami kelebihan serta keterbatasannya.

## 📂 Struktur Repository

```
unsupervised-/
├── README.md
└── praktikum_unsupervised.ipynb
```

| File | Keterangan |
|---|---|
| [`praktikum_unsupervised.ipynb`](./praktikum_unsupervised.ipynb) | Notebook utama yang berisi proses pengolahan data, PCA, clustering, evaluasi, dan output analisis. |
| `README.md` | Dokumentasi project, metode, hasil, dan panduan menjalankan notebook. |

## 🌸 Dataset

Notebook menggunakan **Iris Dataset** yang tersedia secara langsung melalui `sklearn.datasets.load_iris`. Dataset ini umum digunakan untuk latihan analisis data dan machine learning.

| Informasi | Keterangan |
|---|---|
| Jumlah observasi | 150 bunga |
| Jumlah fitur | 4 fitur numerik |
| Satuan | Sentimeter (cm) |
| Missing value | Tidak ditemukan |
| Sumber dataset | Scikit-learn (`load_iris`) |

### Variabel yang Digunakan

Seluruh fitur yang digunakan dalam clustering merupakan ukuran bagian bunga Iris.

| Fitur | Penjelasan |
|---|---|
| `sepal length (cm)` | Panjang kelopak bunga (sepal). |
| `sepal width (cm)` | Lebar kelopak bunga (sepal). |
| `petal length (cm)` | Panjang mahkota bunga (petal). |
| `petal width (cm)` | Lebar mahkota bunga (petal). |

Notebook mengambil fitur melalui `iris.data` dan menyimpannya sebagai `X`. Dengan demikian, label spesies tidak digunakan sebagai target dalam proses pembentukan cluster. Pendekatan ini sesuai dengan tujuan latihan unsupervised learning.

## 🔄 Alur Analisis

Secara umum, tahapan dalam notebook berjalan sebagai berikut:

```text
Memuat Iris Dataset
        |
        v
Memeriksa Bentuk Data dan Missing Value
        |
        v
Standardisasi Fitur
        |
        v
Reduksi Dimensi dengan PCA
        |
        v
Clustering dengan K-Means
        |
        v
Evaluasi Jumlah Cluster
        |
        v
Perbandingan dengan Agglomerative Clustering
        |
        v
Eksperimen Gaussian Mixture Model
```

### 1. Memuat dan Memeriksa Data

Dataset dimuat menggunakan `load_iris(as_frame=True)`. Pemeriksaan awal menunjukkan:

- Bentuk data adalah **150 baris dan 4 kolom**.
- Jumlah missing value adalah **0**.
- Seluruh fitur yang dipakai berupa data numerik.

Pemeriksaan ini dilakukan untuk memastikan data siap digunakan pada proses standardisasi dan clustering.

### 2. Standardisasi dengan StandardScaler

Notebook menggunakan `StandardScaler` untuk mengubah skala setiap fitur. Proses ini membuat setiap fitur memiliki rata-rata mendekati 0 dan standar deviasi mendekati 1.

Standardisasi penting karena ukuran fitur yang memiliki rentang lebih besar dapat memengaruhi perhitungan jarak pada algoritma seperti K-Means. Setelah transformasi, rata-rata setiap kolom hasil standardisasi tercatat sangat dekat dengan 0.

Notebook juga memberikan contoh singkat `pd.get_dummies()` pada variabel kategori `lokasi` yang berisi Desa dan Kota. Contoh ini memperlihatkan bagaimana data kategori diubah menjadi kolom numerik biner. Contoh tersebut merupakan demonstrasi terpisah, bukan bagian dari fitur Iris yang digunakan untuk clustering.

### 3. Reduksi Dimensi dengan PCA

Principal Component Analysis (PCA) digunakan untuk merangkum empat fitur awal menjadi dua komponen utama, yaitu PC1 dan PC2.

Hasil proporsi variasi yang dijelaskan:

| Komponen | Explained Variance Ratio |
|---|---:|
| PC1 | 72.96% |
| PC2 | 22.85% |
| **Total** | **95.81%** |

Artinya, dua komponen utama dapat mempertahankan sekitar **95.81% variasi** dari data yang telah distandardisasi. Notebook juga membuat scatter plot PC1 dan PC2 untuk membantu melihat pola sebaran data dalam dua dimensi.

PCA membantu menyederhanakan visualisasi dan analisis, tetapi dua komponen tersebut tetap merupakan gabungan matematis dari fitur awal, bukan variabel baru yang diukur secara langsung.

## 🧠 Metode yang Digunakan

### 1. K-Means Clustering

K-Means membagi data menjadi sejumlah cluster yang ditentukan sebelumnya. Algoritma ini mengelompokkan observasi berdasarkan kedekatannya terhadap pusat cluster (centroid).

Pengaturan yang digunakan pada percobaan utama:

- Jumlah cluster: `n_clusters=3`
- Pengulangan inisialisasi: `n_init=10`
- Random seed: `random_state=42`

Notebook menjalankan K-Means pada data hasil standardisasi dan juga pada hasil transformasi PCA. Hasil pengelompokan kemudian dievaluasi menggunakan Silhouette Score dan Inertia.

### 2. Menentukan Jumlah Cluster

Notebook mencoba jumlah cluster dari **k = 2 sampai k = 6**. Dua ukuran yang dicatat adalah:

- **Inertia**: jumlah kuadrat jarak anggota cluster terhadap centroid masing-masing. Nilai yang lebih kecil menunjukkan anggota cluster lebih dekat ke centroid, tetapi biasanya Inertia akan terus turun ketika jumlah cluster ditambah.
- **Silhouette Score**: mengukur seberapa dekat suatu observasi dengan cluster-nya dibandingkan dengan cluster lain. Nilai mendekati 1 menunjukkan pemisahan cluster yang lebih baik, nilai sekitar 0 menunjukkan cluster saling berdekatan, sedangkan nilai negatif dapat mengindikasikan penempatan cluster yang kurang sesuai.

### 3. Agglomerative Clustering

Agglomerative Clustering merupakan metode hierarchical clustering dengan pendekatan bottom-up. Pada awalnya setiap observasi dianggap sebagai satu cluster, kemudian cluster yang paling dekat digabung secara bertahap.

Notebook menggunakan:
- Jumlah cluster: `n_clusters=3`
- Linkage: `ward`
- Data masukan: fitur yang telah distandardisasi.

Metode Ward menggabungkan kelompok dengan mempertimbangkan peningkatan variasi di dalam cluster.

### 4. Gaussian Mixture Model (GMM)

Gaussian Mixture Model mengasumsikan data terbentuk dari gabungan beberapa distribusi Gaussian. Berbeda dari K-Means yang menempatkan setiap observasi ke satu cluster secara langsung, GMM dapat memberikan probabilitas keanggotaan observasi pada setiap komponen.

Pengaturan pada notebook:

- Jumlah komponen: `n_components=3`
- Tipe covariance: `full`
- Jumlah inisialisasi: `n_init=3`
- Random seed: `random_state=42`

Notebook menggunakan `predict_proba()` untuk melihat probabilitas keanggotaan data pertama pada setiap komponen.

## 📊 Hasil dan Pembahasan

### 1. Hasil PCA

Dua komponen utama menjelaskan sekitar **95.81%** variasi data:

- PC1 menjelaskan 72.96%.
- PC2 menjelaskan 22.85%.

Hasil ini menunjukkan bahwa representasi dua dimensi sudah mempertahankan sebagian besar informasi variasi dari empat fitur awal. Karena itu, PCA dapat membantu menampilkan pola data dengan lebih sederhana.

### 2. Hasil K-Means pada Data PCA

Pada percobaan K-Means dengan tiga cluster di ruang PCA, hasil yang tercatat adalah:

| Ukuran Evaluasi | Hasil |
|---|---:|
| Jumlah cluster | 3 |
| Silhouette Score | 0.5092 |
| Inertia | 115.0208 |

Silhouette Score sebesar 0.5092 menunjukkan bahwa pemisahan cluster pada percobaan tersebut cukup terlihat, walaupun masih terdapat kemungkinan beberapa kelompok saling berdekatan. Inertia menggambarkan jumlah variasi jarak anggota terhadap pusat cluster dan perlu dibaca bersama jumlah cluster serta ukuran evaluasi lainnya.

### 3. Perbandingan Jumlah Cluster K-Means

Hasil percobaan pada data yang telah distandardisasi:

| Jumlah Cluster (k) | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 222.36 | 0.5818 |
| 3 | 139.82 | 0.4599 |
| 4 | 114.09 | 0.3869 |
| 5 | 90.93 | 0.3459 |
| 6 | 81.54 | 0.3171 |

**Interpretasi:**

- Inertia terus menurun ketika jumlah cluster bertambah. Hal ini wajar karena semakin banyak cluster, anggota kelompok cenderung semakin dekat dengan centroid masing-masing.
- Silhouette Score tertinggi pada rentang pengujian ini diperoleh saat **k = 2**, yaitu 0.5818.
- Ketika jumlah cluster dinaikkan menjadi 3 sampai 6, Silhouette Score pada hasil ini justru menurun.
- Berdasarkan Silhouette Score saja, k = 2 menjadi pilihan yang lebih baik di antara nilai k yang diuji. Namun, pemilihan jumlah cluster tetap perlu mempertimbangkan tujuan analisis dan pola data.

### 4. Hasil Agglomerative Clustering

Dengan tiga cluster dan Ward linkage, notebook menghasilkan:

| Ukuran Evaluasi | Hasil |
|---|---:|
| Jumlah cluster | 3 |
| Silhouette Score | 0.4467 |

Nilai tersebut lebih rendah dibandingkan hasil K-Means tiga cluster pada ruang PCA (0.5092). Namun, keduanya dihitung pada representasi data yang berbeda: hasil Agglomerative dinilai pada data standardisasi, sedangkan hasil K-Means tersebut dinilai pada data PCA. Karena itu, angka ini belum merupakan perbandingan yang sepenuhnya setara.

### 5. Hasil Gaussian Mixture Model

GMM dijalankan dengan tiga komponen. Untuk observasi pertama, probabilitas keanggotaan yang tercatat adalah:

| Komponen | Probabilitas |
|---|---:|
| Komponen 1 | Mendekati 1.0000 |
| Komponen 2 | Mendekati 0 |
| Komponen 3 | Mendekati 0 |

Jumlah probabilitasnya adalah **1.0**. Artinya, berdasarkan model yang terbentuk, observasi pertama memiliki probabilitas keanggotaan yang sangat tinggi pada komponen pertama.

Notebook belum mencatat metrik evaluasi keseluruhan seperti Silhouette Score atau BIC/AIC untuk GMM. Oleh karena itu, hasil probabilitas ini hanya digunakan untuk memperlihatkan cara kerja prediksi probabilistik GMM, bukan untuk menyimpulkan bahwa GMM merupakan model terbaik.

## 📝 Kesimpulan

Berdasarkan eksperimen dalam notebook:

1. Iris Dataset memiliki 150 observasi, empat fitur numerik, dan tidak memiliki missing value.
2. StandardScaler digunakan agar skala seluruh fitur lebih sebanding sebelum clustering.
3. PCA merangkum empat fitur menjadi dua komponen dengan total explained variance sekitar 95.81%.
4. Dalam percobaan jumlah cluster k = 2 sampai k = 6 pada data standardisasi, Silhouette Score tertinggi diperoleh pada k = 2 sebesar 0.5818.
5. K-Means dengan tiga cluster pada ruang PCA menghasilkan Silhouette Score 0.5092.
6. Agglomerative Clustering dengan tiga cluster menghasilkan Silhouette Score 0.4467 pada data standardisasi.
7. GMM memperlihatkan probabilitas keanggotaan cluster, sehingga pendekatannya berbeda dari penentuan cluster secara langsung pada K-Means.

Secara keseluruhan, praktikum ini menunjukkan bahwa pemilihan metode dan jumlah cluster memengaruhi hasil pengelompokan. Evaluasi perlu dilakukan dengan representasi data dan metrik yang konsisten sebelum menyimpulkan metode mana yang paling sesuai.

## ▶️ Cara Menjalankan Notebook

### Menggunakan Google Colab

1. Buka file [`praktikum_unsupervised.ipynb`](./praktikum_unsupervised.ipynb).
2. Pilih opsi untuk membuka notebook di Google Colab atau upload file tersebut ke Colab.
3. Pastikan runtime menggunakan Python 3.
4. Jalankan cell dari bagian awal sampai akhir secara berurutan.

### Menggunakan Jupyter Notebook

Clone repository terlebih dahulu:

```bash
git clone https://github.com/dzuraihandy/unsupervised-.git
cd unsupervised-
```

Install library yang diperlukan:

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

Jalankan notebook:

```bash
jupyter notebook praktikum_unsupervised.ipynb
```

## 📚 Library yang Digunakan

| Library | Fungsi |
|---|---|
| NumPy | Mendukung operasi numerik dan array. |
| Pandas | Mengelola dan menampilkan data dalam bentuk tabel. |
| Matplotlib | Membuat visualisasi, termasuk scatter plot PCA. |
| Scikit-learn | Menyediakan dataset Iris, preprocessing, PCA, algoritma clustering, dan evaluasi. |

Modul Scikit-learn yang digunakan antara lain `load_iris`, `StandardScaler`, `PCA`, `KMeans`, `AgglomerativeClustering`, `GaussianMixture`, dan `silhouette_score`.

## ⚠️ Catatan dan Keterbatasan

- Hasil clustering dapat berubah jika parameter, jumlah cluster, atau data yang digunakan berubah.
- Nomor label cluster seperti 0, 1, dan 2 hanya penanda kelompok. Nomor tersebut bukan urutan kualitas atau nama spesies.
- Nilai Silhouette Score sebaiknya dibandingkan pada ruang fitur dan data yang sama agar interpretasinya adil.
- Pada notebook, ada percobaan K-Means yang labelnya dibuat dari data standardisasi tetapi Silhouette Score dihitung menggunakan data PCA. Ada pula percobaan berikutnya yang menjalankan K-Means langsung pada data PCA. Perbedaan ini perlu diperhatikan ketika membaca hasil.
- Tabel pemilihan k menggunakan data standardisasi, sedangkan hasil K-Means tiga cluster pada bagian lain juga dievaluasi di ruang PCA. Hasil tersebut tidak boleh dianggap sebagai satu pengujian yang identik.
- Notebook mengimpor `adjusted_rand_score`, tetapi metrik tersebut belum digunakan dalam perhitungan yang tersimpan.
- Praktikum ini merupakan latihan eksplorasi metode clustering, bukan model produksi atau kesimpulan ilmiah mengenai spesies bunga.

## 👤 Author

**Dzu Fadli Raihandy**

---

<p align="center">
  <i>Unsupervised Learning Practicum — Data Preprocessing, PCA, and Clustering</i>
</p>
