# Proyek Akhir Klastering K-Means: Census Income (Adult)

Mata Kuliah Pembelajaran Mesin (INF62325) · Cabang C: Klastering K-Means
Program Studi Informatika · UIN Siber Syekh Nurjati Cirebon

**Kelompok 5**

| Nama                     | NIM        |
| ------------------------ | ---------- |
| Abdullah Assegaf         | 2488010076 |
| Tanu Hasyim              | 2488010011 |
| Mohammad Satria Dinilhaq | 2488010064 |

**Paket dataset:** Census Income (Adult), UCI Machine Learning Repository.
**Versi scikit-learn:** `[ISI: versi yang tercetak di sel 0, contoh 1.6.1]`

---

## 1. Struktur repositori

```
proyek-akhir-klastering/
├── README.md
├── data/
│   ├── raw.csv            salinan asli, tidak pernah diubah
│   └── data_bersih.csv    data bersih, dipakai ketiga varian apa adanya
├── gambar/
│   ├── eda_distribusi.png
│   └── eda_korelasi.png
├── notebook/
│   └── 01_penyiapan_data.ipynb
└── laporan/
    └── proposal.pdf
```

## 2. Alur kerja Tahap 1 (Penyiapan Data)

Seluruh tahap ini dikerjakan **satu kali oleh kelompok**. Hasilnya, `data_bersih.csv`, dipakai ketiga anggota tanpa diubah, sehingga ketiga varian berjalan di atas data yang sama.

### 2.1 Penyusunan dataset

Dataset UCI Adult tersedia dalam beberapa berkas. Berkas `adult.data` (32.561 baris) dan `adult.test` (16.281 baris) digabung menjadi satu CSV (`adult_combined.csv`, 48.842 baris, 16 kolom). Langkah penyusunannya:

- Nama kolom diambil dari `adult.names` dan dipasang sebagai header.
- Baris komentar di awal `adult.test` dan baris kosong dibuang.
- Titik di akhir label `income` pada `adult.test` (`<=50K.`) dihapus agar seragam dengan `adult.data`.
- Ditambahkan kolom `split` (`train` atau `test`) sebagai penanda asal baris.
- Berkas `adult.names`, `old_adult.names`, dan `Index` hanya dokumentasi dan tidak masuk ke data.

Nilai hilang pada sumber ditulis sebagai teks `?` (`workclass` 2.799, `occupation` 2.809, `native-country` 857). Teks `?` dipertahankan apa adanya di `raw.csv`.

### 2.2 Eksplorasi (sel 1.2 sampai 1.5)

- `raw.csv` disimpan langsung dari data yang dibaca, tanpa perubahan. Tanda `?` tidak diganti menjadi sel kosong agar salinan tetap identik dengan sumber.
- Ditemukan **29 baris duplikat**.
- Tidak ada kolom identitas. Pada kolom teks, tidak ada yang jumlah nilai uniknya mendekati jumlah baris (maksimum 41 nilai unik). Karena itu `ID_COL` diubah menjadi `None`.
- Satu baris data mewakili **satu responden sensus (satu orang)**, bukan transaksi, sehingga tidak diperlukan agregasi.
- Skala antarkolom sangat berbeda: rasio nilai maksimum terbesar (`fnlwgt`, 1.490.400) terhadap terkecil (`education-num`, 16) adalah **93.150 kali**. Karena itu penskalaan wajib.
- `capital-gain` dan `capital-loss` sangat condong ke kanan (skew sekitar 11,89 dan 4,57) karena sekitar 92% dan 95% barisnya bernilai nol.

### 2.3 Pembersihan (sel 1.7)

Pembersihan dilakukan sekali atas seluruh data, dengan urutan:

1. **Buang duplikat:** 29 baris dibuang (48.842 menjadi 48.813 baris).
2. **Pisahkan kolom identitas:** tidak ada, langkah ini dilewati.
3. **Buang kolom non-numerik:** 10 kolom dibuang (`workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`, `income`, `split`). K-Means hanya memakai fitur numerik, tanpa one-hot. Kolom `income` yang bersifat label ikut keluar lewat langkah ini.
4. **Imputasi median:** 0 nilai diimputasi, karena keenam kolom numerik tidak memiliki nilai kosong. Kolom yang berisi `?` seluruhnya bertipe teks dan sudah dibuang pada langkah 3.
5. **Pembatasan pencilan (clipping, baris tidak dibuang):**

| Kolom          | Metode                | Nilai dibatasi  |
| -------------- | --------------------- | --------------- |
| age            | IQR × 1,5             | 215 (0,44%)     |
| fnlwgt         | IQR × 1,5             | 1.453 (2,98%)   |
| education-num  | IQR × 1,5             | 1.789 (3,67%)   |
| capital-gain   | persentil 1 sampai 99 | 391 (0,80%)     |
| capital-loss   | persentil 1 sampai 99 | 456 (0,93%)     |
| hours-per-week | IQR × 1,5             | 13.489 (27,63%) |

**Total nilai dibatasi: 17.793.**

Fitur akhir: 6 kolom numerik (`age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`).

## 3. Keputusan yang ditetapkan

| No  | Keputusan                                                                                                   | Alasan                                                                                                                                                                                                                                                                  |
| --- | ----------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Pembersihan dilakukan sekali oleh kelompok, tanpa pemisahan data latih dan uji                              | Klastering tidak punya label yang diuji; yang dijaga adalah kesamaan data antaranggota dan antara notebook dengan aplikasi web                                                                                                                                          |
| 2   | `raw.csv` tidak pernah diubah, termasuk tanda `?`                                                           | Menjaga keterlacakan data terhadap sumber                                                                                                                                                                                                                               |
| 3   | `ID_COL = None`                                                                                             | Dataset tidak memiliki kolom identitas                                                                                                                                                                                                                                  |
| 4   | Hanya fitur numerik yang dipakai; kolom teks dibuang, tanpa one-hot                                         | Sesuai rancangan K-Means pada manual proyek; pernyataan ini harus cocok dengan yang dijalankan                                                                                                                                                                          |
| 5   | Pencilan dibatasi, bukan dibuang                                                                            | Baris pencilan dapat menjadi segmen yang ingin ditemukan                                                                                                                                                                                                                |
| 6   | `capital-gain` dan `capital-loss` dibatasi dengan **persentil 1 sampai 99**, bukan IQR                      | Kuartil pertama dan ketiga keduanya 0, sehingga IQR = 0 dan batas IQR menjadi 0; aturan IQR akan memotong seluruh nilai bukan nol sehingga kedua kolom menjadi konstan. Persentil mempertahankan variasi (113 dan 58 nilai unik) dan hanya memotong ekor paling ekstrem |
| 7   | `IQR_PENGALI` tetap **1,5**                                                                                 | Petunjuk menaikkan pengali bersyarat pada Silhouette yang rendah, yang baru dapat diukur di Bagian 3. Belum ada dasar data untuk menaikkannya                                                                                                                           |
| 8   | `hours-per-week` (27,63% dibatasi) dicatat sebagai temuan dan dievaluasi ulang setelah Silhouette diketahui | Angkanya di atas ambang peringatan 25%; keputusan akhir menunggu hasil pemodelan                                                                                                                                                                                        |
| 9   | Penskalaan tidak dilakukan pada tahap pembersihan                                                           | Dilakukan di dalam tiap varian, lalu `StandardScaler` di-fit satu kali pada data bersih dan disimpan sebagai `scaler.pkl`                                                                                                                                               |
| 10  | Seleksi fitur tidak dilakukan pada tahap ini; keenam kolom numerik dipertahankan, termasuk `fnlwgt`         | Pemilihan fitur dimaksudkan terjadi di tahap varian berdasarkan hasil eksplorasi; `fnlwgt` adalah bobot sampel survei, bukan ciri seseorang, sehingga perlu diuji pengaruhnya                                                                                           |
| 11  | Berkas `alat.py` tidak diubah                                                                               | Dipakai bersama ketiga varian agar tabel perbandingan sah                                                                                                                                                                                                               |

## 4. Pernyataan urutan kerja

Pada cabang klastering tidak ada pemisahan data latih dan data uji, karena tidak ada label yang diuji. Pembersihan dilakukan sekali atas seluruh data: buang duplikat (29 baris), pisahkan kolom identitas (tidak ada pada dataset ini), buang kolom non-numerik (10 kolom), imputasi median (0 nilai), lalu pembatasan pencilan. Pencilan dibatasi dengan IQR 1,5 pada empat kolom (`age`, `fnlwgt`, `education-num`, `hours-per-week`) dan dengan persentil 1 sampai 99 pada `capital-gain` dan `capital-loss`, karena kuartil kedua kolom itu bernilai nol sehingga IQR = 0. Total 17.793 nilai dibatasi. Hasilnya disimpan sebagai `data_bersih.csv` dan dipakai ketiga varian apa adanya. Penskalaan tidak dilakukan pada tahap pembersihan, melainkan di dalam tiap varian dan sekali lagi saat model final dilatih: `StandardScaler` di-fit satu kali pada data bersih, lalu disimpan sebagai `scaler.pkl` dan dipakai aplikasi web dengan `transform`, bukan `fit_transform`. Pengodean kategori tidak dipakai, karena pada K-Means hanya fitur numerik yang dipakai.

**Perbedaan dari cabang klasifikasi.** Pada k-NN urutan wajibnya adalah bersihkan, pisahkan data, baru skalakan, karena penskalaan sebelum pemisahan membocorkan statistik data uji ke pelatihan. Pada klastering tidak ada pemisahan, sehingga yang dijaga bukan kebocoran antarhimpunan, melainkan kesamaan skala antara notebook dan aplikasi web.

## 5. Catatan untuk tahap berikutnya

- Setelah Silhouette diketahui di Bagian 3, evaluasi ulang `IQR_PENGALI` dan kolom `hours-per-week`. Kalau pengali diubah, `data_bersih.csv` harus dibuat ulang dan **dibagikan ulang ke ketiga anggota**, dan README ini diperbarui.
- Pengaruh `fnlwgt` terhadap klaster perlu diuji pada tahap varian.

## Perbandingan Tiga Kriteria Penentuan k

Ketiga varian memakai himpunan fitur dan penskalaan yang sama, sehingga yang dibandingkan benar-benar kriteria pemilihan k.

| Varian   | Dikerjakan | Kriteria             | Cara memilih             | k terpilih | Silhouette | Davies-Bouldin | Inertia |
| :------- | :--------- | :------------------- | :----------------------- | ---------: | ---------: | -------------: | ------: |
| Varian 1 | Anggota 1  | Metode Elbow         | titik siku kurva inertia |          5 |     0.2437 |         1.2454 |  140380 |
| Varian 2 | Anggota 2  | Silhouette Score     | nilai tertinggi          |          2 |     0.4895 |         0.8304 |  243936 |
| Varian 3 | Anggota 3  | Davies-Bouldin Index | nilai terendah           |          2 |     0.4895 |         0.8304 |  243936 |

**k yang dipakai untuk model final: 5** (ditetapkan kelompok lewat K_KELOMPOK (usulan otomatis: 2)).

> Kolom Inertia tidak dibandingkan antarbaris dengan k berbeda, karena inertia selalu turun ketika k bertambah.

Model final memakai k = 5, yang ditetapkan kelompok lewat K_KELOMPOK dengan Elbow sebagai dasar utama dan keterbacaan segmen sebagai pertimbangan pendukung. Usulan otomatis notebook sebenarnya k = 2, karena Silhouette (0,4895) dan Davies-Bouldin (0,8304) sama-sama menunjuknya, sedangkan Elbow menunjuk k = 5. Kami tidak memakai usulan itu karena pada k = 2 klaster kecilnya (2.238 baris, 4,6%) hampir seluruhnya terdiri dari orang yang mencatat capital loss (2.238 dari 2.282 baris dengan capital loss di atas nol), sedangkan 95,4% sisanya tetap satu kelompok besar tanpa pembeda. Jadi "dua segmen" itu hanya memisahkan satu fitur yang bernilai nol pada 95% baris, bukan dua tipe penduduk. Perbedaan antarkriteria masuk akal: Silhouette dan Davies-Bouldin dihitung dari jarak ke klaster tetangga atau antarpusat, sehingga satu klaster kecil yang sangat jauh langsung mengangkat nilainya, sedangkan Elbow hanya melihat penurunan inertia dan baru melandai setelah k = 5 sampai 7. Pada k = 5 muncul lima kelompok yang dapat dibaca: pekerja muda (41,9%), senior dengan jam kerja lebih sedikit (27,6%), pekerja jam panjang (21,5%), kelompok capital gain tinggi (4,4%), dan kelompok capital loss (4,6%). Mutunya dilaporkan apa adanya: Silhouette pada k = 5 hanya 0,2437 (di bawah 0,25) dan Davies-Bouldin 1,2454, artinya data ini bersifat kontinu dan struktur klasternya lemah. Soal himpunan fitur, penyaringan pada k = 5 tidak membuang satu fitur pun (tidak ada pasangan berkorelasi di atas 0,9 dan tidak ada fitur dengan simpangan maksimum di bawah 0,25 sd), sehingga himpunan A dan B sama-sama 6 fitur dengan Silhouette identik. Pada k = 2 penyaringan justru membuang age dan fnlwgt serta menaikkan Silhouette dari 0,4895 ke 0,6188, tetapi kenaikan itu semu karena age adalah salah satu pembeda utama pada k = 5 (simpangan –0,78 sampai +1,03 sd). Yang dikorbankan: nilai Silhouette jauh lebih rendah daripada k = 2; dua segmen kecil ditentukan oleh fitur yang 92 sampai 95% barisnya nol sehingga peka terhadap pencilan; dan fnlwgt tetap menjadi fitur padahal merupakan bobot sampel survei, bukan sifat individu yang dapat diisi pengguna aplikasi.
