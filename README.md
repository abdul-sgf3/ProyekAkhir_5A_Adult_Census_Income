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
**Versi scikit-learn:** `1.6.1` (dicatat dari sel 6.2 dan sama dengan `requirements.txt`)

---

## 1. Struktur repositori

```
proyek-akhir-klastering/
├── app.py                       aplikasi Streamlit (di akar)
├── requirements.txt
├── alat.py
├── README.md
├── model/
│   ├── model.pkl
│   ├── scaler.pkl
│   ├── fitur.pkl
│   └── segmen.json
├── data/
│   ├── raw.csv                  salinan asli, tidak pernah diubah
│   ├── data_bersih.csv          data bersih, dipakai ketiga varian apa adanya
│   ├── hasil_klaster.csv
│   ├── contoh_nilai_masukan.csv
│   ├── tabel_perbandingan.md
│   ├── tabel_perbandingan.csv
│   ├── keputusan_k.json
│   ├── pemilihan_fitur.json
│   └── hasil_varian/
│       ├── varian1.json
│       ├── varian2.json
│       └── varian3.json
├── gambar/
│   ├── eda_distribusi.png
│   ├── eda_korelasi.png
│   ├── varian1_elbow.png
│   ├── varian2_silhouette.png
│   ├── varian3_davies_bouldin.png
│   └── pemilihan_fitur.png
├── notebook/
│   ├── 01_penyiapan_data.ipynb
│   ├── 03_varian_1.ipynb
│   ├── 03_varian_2.ipynb
│   ├── 03_varian_3.ipynb
│   ├── 04_perbandingan.ipynb
│   ├── 05_model_final.ipynb
│   └── 06_aplikasi.ipynb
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

---

# Tahap 4 (Pertemuan 14): Model Final dan Aplikasi Web

Tahap ini dikerjakan **satu kali oleh kelompok** dalam satu sesi Colab (Bagian 6 dan Bagian 7), di atas `data_bersih.csv` dan `pemilihan_fitur.json` yang sama dengan tahap sebelumnya.

## 6. Tautan aplikasi

| Item                      | Isi                                                        |
| ------------------------- | ---------------------------------------------------------- |
| **URL aplikasi publik**   | `https://proyekakhir5aadultcensusincome.streamlit.app/`    |
| Repositori GitHub         | `https://github.com/abdul-sgf3/ProyekAkhir_5A_Adult_Census_Income.git`             |
| Versi Python di Streamlit | 3.12 (dipilih di Advanced settings sebelum Deploy)         |
| Versi scikit-learn        | 1.6.1 (pelatihan dan `requirements.txt` sama)              |

## 7. Model final (Bagian 6)

### 7.1 Konfigurasi

| Parameter          | Nilai                                                                                          |
| ------------------ | ---------------------------------------------------------------------------------------------- |
| Algoritma          | K-Means                                                                                        |
| Jumlah klaster (k) | 5, ditetapkan kelompok lewat `K_KELOMPOK` (usulan otomatis notebook: 2)                        |
| Himpunan fitur     | B, 6 fitur: `age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week` |
| Data latih         | `data_bersih.csv`, 48.813 baris                                                                |
| Penskalaan         | `StandardScaler`, di-fit satu kali pada data bersih, disimpan sebagai `scaler.pkl`             |
| Silhouette         | 0,2437                                                                                         |
| Davies-Bouldin     | 1,2454                                                                                         |
| Inertia            | 140.380                                                                                        |
| ARI rata-rata      | 0,995 (kestabilan klaster antar-inisialisasi acak)                                             |

Himpunan A dan B sama persis (tidak ada fitur yang dibuang), sehingga himpunan B dipakai karena memenuhi aturan "fitur lebih sedikit tetap dipilih bila selisih di bawah 0,01". ARI 0,995 menunjukkan bahwa meskipun Silhouette rendah, pembagian lima klaster stabil dan tidak berubah-ubah antar-pelatihan.

### 7.2 Berkas model

| Berkas                  | Isi                                                                                                   |
| ----------------------- | ----------------------------------------------------------------------------------------------------- |
| `model/model.pkl`       | K-Means terlatih (k = 5)                                                                              |
| `model/scaler.pkl`      | `StandardScaler` terlatih; dipakai aplikasi dengan `transform`, bukan `fit_transform`                 |
| `model/fitur.pkl`       | Urutan keenam fitur; urutan kolom aplikasi diambil dari sini                                          |
| `model/segmen.json`     | Nama segmen, profil relatif, saran tindakan, label dan satuan isian, rentang nilai, keterbatasan      |
| `data/hasil_klaster.csv` | Klaster tiap baris `data_bersih.csv`, dipakai untuk membandingkan hasil aplikasi dengan notebook    |
| `data/contoh_nilai_masukan.csv` | 20 contoh isian untuk menguji form                                                            |

### 7.3 Segmen hasil interpretasi kelompok

Nama dan saran tindakan ditulis kelompok sendiri di sel 6.3 (`nama_diisi_manual = true`), bukan nama otomatis. Nomor segmen mengikuti urutan keluaran model dan berbeda dari urutan penyebutan pada bagian perbandingan di atas.

| Segmen | Nama                                                       | Anggota | Porsi  |
| :----- | :--------------------------------------------------------- | ------: | -----: |
| 0      | Pekerja usia lebih tua dengan jam kerja di bawah rata-rata | 13.461  | 27,6%  |
| 1      | Pemilik keuntungan modal besar dan berpendidikan tinggi    |  2.142  |  4,4%  |
| 2      | Pekerja dengan jam kerja panjang                           | 10.512  | 21,5%  |
| 3      | Pemilik kerugian modal besar                               |  2.239  |  4,6%  |
| 4      | Pekerja muda dengan jam kerja di bawah rata-rata           | 20.459  | 41,9%  |

Profil relatif (simpangan rata-rata klaster terhadap rata-rata seluruh data, dalam satuan simpangan baku pada data terskala):

| Fitur          |   Seg. 0 |   Seg. 1 |   Seg. 2 |   Seg. 3 |   Seg. 4 |
| :------------- | -------: | -------: | -------: | -------: | -------: |
| age            |    +1,03 |    +0,52 |    +0,04 |    +0,23 |    −0,78 |
| fnlwgt         |    −0,25 |    −0,01 |    −0,07 |    −0,00 |    +0,20 |
| education-num  |    −0,18 |    +0,81 |    +0,33 |    +0,37 |    −0,17 |
| capital-gain   |    −0,17 |    +4,25 |    −0,18 |    −0,25 |    −0,21 |
| capital-loss   |    −0,22 |    −0,22 |    −0,22 |    +4,53 |    −0,22 |
| hours-per-week |    −0,43 |    +0,57 |    +1,43 |    +0,27 |    −0,54 |

Dasar penamaan (tiap nama dapat ditelusuri ke kolom data):

| Segmen | Ciri terkuat                                         | Saran tindakan di aplikasi                                                              |
| :----- | :--------------------------------------------------- | :-------------------------------------------------------------------------------------- |
| 0      | `age` +1,03; `hours-per-week` −0,43                  | Tawarkan pekerjaan paruh waktu yang fleksibel dan layanan persiapan masa pensiun.       |
| 1      | `capital-gain` +4,25; `education-num` +0,81          | Tawarkan layanan perencanaan investasi dan pajak atas keuntungan modal.                 |
| 2      | `hours-per-week` +1,43; `education-num` +0,33        | Perhatikan beban kerja; pertimbangkan jam kerja fleksibel dan program kesejahteraan.    |
| 3      | `capital-loss` +4,53; `education-num` +0,37          | Tawarkan konsultasi pengelolaan risiko investasi dan perencanaan keuangan.              |
| 4      | `age` −0,78; `hours-per-week` −0,54                  | Tawarkan pelatihan keterampilan dan program pengembangan karier awal.                   |

Segmen 1 dan 3 masing-masing hanya dibentuk oleh satu fitur yang bernilai nol pada 92% dan 95% baris. Keduanya adalah ekor yang dibatasi persentil 1–99, bukan "tipe penduduk" yang tegas.

### 7.4 Pemeriksaan hasil

| Pemeriksaan                                                                   | Hasil                                                                  |
| ----------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| Muat ulang `model.pkl`, `scaler.pkl`, `fitur.pkl` memberi prediksi identik (sel 6.2) | LOLOS                                                           |
| Prediksi model tersimpan atas 48.813 baris `data_bersih.csv` dibandingkan dengan kolom `cluster` di `hasil_klaster.csv` | 48.813 dari 48.813 cocok |
| Jumlah anggota per klaster pada `hasil_klaster.csv` sama dengan `segmen.json` | Cocok (13.461 / 2.142 / 10.512 / 2.239 / 20.459)                       |
| Ringkasan sel 7.4                                                             | `Hasil: 17 lulus, 0 gagal, 0 perlu diperiksa`                   |

## 8. Aplikasi web (Bagian 7)

`app.py` ada di akar repositori dan mematuhi tiga aturan aplikasi:

| Aturan                                  | Pelaksanaan di `app.py`                                                                                                  |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| Satu kasus, bukan satu berkas           | Form `satu_kasus` dengan enam isian angka; tidak ada `st.file_uploader`                                                  |
| Memberi informasi yang belum diketahui  | Menampilkan nama segmen, saran tindakan, ciri khas segmen, posisi nilai pengguna terhadap rata-rata, dan daftar seluruh segmen |
| Memakai scaler tersimpan dengan `transform` | Fungsi `muat()` memuat ketiga berkas model dengan `joblib.load`; `X_skala = scaler.transform(X)` memakai `X` yang kolomnya diurutkan dengan `fitur` dari `fitur.pkl`; model tidak dilatih ulang |

Isian di aplikasi dan batas nilainya (diambil dari data bersih, setelah pembatasan pencilan):

| Isian                 | Satuan            | Rentang yang diterima |
| --------------------- | ----------------- | --------------------: |
| Usia                  | tahun             |             17 – 78   |
| Bobot sampel sensus   | bobot             |   12.285 – 417.717,5  |
| Tingkat pendidikan    | tahun pendidikan  |            4,5 – 16   |
| Keuntungan modal      | USD               |            0 – 15.024 |
| Kerugian modal        | USD               |             0 – 2.001 |
| Jam kerja per minggu  | jam               |         32,5 – 52,5   |

Isi `requirements.txt` (versi scikit-learn sama dengan saat pelatihan):

```
streamlit
scikit-learn==1.6.1
pandas
joblib
```

### 8.1 Publikasi

| Langkah                                                              | Status                                    |
| -------------------------------------------------------------------- | ----------------------------------------- |
| Repositori publik, `app.py` di akar, folder `model/` terunggah (4 berkas) | sudah               |
| Deploy di Streamlit Community Cloud dengan Python 3.12               | sudah                    |
| Log pemasangan menunjukkan `Downloaded scikit-learn`, bukan `Building` | sudah                  |
| Dibuka dari ponsel tanpa Wi-Fi dan tanpa akun                        | sudah                    |
| Hasil aplikasi untuk satu contoh isian cocok dengan `hasil_klaster.csv` | sudah                 |

Contoh yang dapat dipakai untuk membandingkan (nilai dari `contoh_nilai_masukan.csv`, hasil dari model tersimpan):

| Usia | Bobot   | Pendidikan | Capital gain | Capital loss | Jam kerja | Segmen yang seharusnya muncul |
| ---: | ------: | ---------: | -----------: | -----------: | --------: | :---------------------------- |
| 39   |  77.516 |         13 |        2.174 |            0 |        40 | 0                             |
| 38   | 215.646 |          9 |            0 |            0 |        40 | 4                             |
| 31   |  45.781 |         14 |       14.084 |            0 |        50 | 1                             |
| 37   | 280.464 |         10 |            0 |            0 |      52,5 | 2                             |

## 9. Keputusan tambahan

| No  | Keputusan                                                                                       | Alasan                                                                                                                                                                     |
| --- | ----------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 12  | Model final memakai k = 5 dan himpunan fitur B (6 fitur)                                        | Mengikuti keputusan Bagian 5 (`keputusan_k.json`, `pemilihan_fitur.json`)                                                                                                  |
| 13  | Model, scaler, dan daftar fitur dilatih ulang dan disimpan dalam satu proses                    | Memastikan ketiganya sepasang; pemeriksaan muat ulang lolos                                                                                                                |
| 14  | Nama segmen dan saran tindakan ditulis manual berdasarkan `profil_relatif`                      | Nama otomatis tidak boleh tampil di aplikasi; tiap nama harus dapat ditelusuri ke kolom data                                                                               |
| 15  | Aplikasi hanya menerima satu kasus lewat form, tanpa unggah berkas                              | Aturan aplikasi nomor 1                                                                                                                                                    |
| 16  | Versi scikit-learn dikunci `==1.6.1` di `requirements.txt` dan Python 3.12 dipilih di Streamlit | Versi pelatihan dan versi aplikasi harus sama; Python 3.12 menyediakan paket siap pasang sehingga scikit-learn tidak dikompilasi                                          |
| 17  | `fnlwgt` tetap menjadi isian aplikasi                                                           | Konsisten dengan keputusan 10 (keenam fitur dipertahankan); keterbatasannya dicatat di bagian 10                                                                          |

## 10. Keterbatasan dan temuan

- **Struktur klaster lemah.** Silhouette 0,2437 dan Davies-Bouldin 1,2454 pada k = 5. Segmen sebaiknya dibaca sebagai pengelompokan pola, bukan kategori yang tegas. Aplikasi menampilkan Silhouette di sidebar dan kalimat keterbatasan dari `segmen.json` pada setiap hasil.
- **`fnlwgt` adalah bobot sampel survei**, bukan ciri individu. Pengguna aplikasi tidak punya nilai ini, sehingga isiannya hanya diisi dengan nilai awal (178.140). Pengaruhnya kecil pada profil (simpangan antarsegmen −0,25 sampai +0,20), tetapi tetap ikut dalam jarak K-Means.
- **Rentang isian sempit karena pembatasan pencilan.** Jam kerja hanya diterima 32,5 sampai 52,5 jam (sisa dari pembatasan IQR yang memotong 27,63% baris) dan pendidikan 4,5 sampai 16. Orang dengan jam kerja 20 atau 70 jam tidak dapat diisikan apa adanya. Ini akibat keputusan 8 yang belum diubah: `IQR_PENGALI` tetap 1,5 dan `data_bersih.csv` tidak dibuat ulang pada tahap ini.
- **Segmen 1 dan 3** ditentukan oleh `capital-gain` dan `capital-loss` yang bernilai nol pada 92% dan 95% baris, sehingga peka terhadap pembatasan persentil.
- **Kolom `segmen` di `data/hasil_klaster.csv`** masih memuat nama otomatis (misalnya `age tinggi, hours-per-week rendah`), bukan nama hasil interpretasi di `segmen.json`. Kolom `cluster` yang dipakai untuk pembandingan sudah benar. Nama otomatis ini tidak boleh dikutip di laporan; rujuk tabel 7.3.
- Model ini untuk latihan metode klastering pada data sensus Adult, bukan untuk keputusan nyata tentang pekerjaan, penghasilan, atau penilaian seseorang.
