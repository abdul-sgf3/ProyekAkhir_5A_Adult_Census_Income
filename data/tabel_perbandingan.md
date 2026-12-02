## Perbandingan Tiga Kriteria Penentuan k

Ketiga varian memakai himpunan fitur dan penskalaan yang sama, sehingga yang dibandingkan benar-benar kriteria pemilihan k.

| Varian   | Dikerjakan   | Kriteria             | Cara memilih             |   k terpilih |   Silhouette |   Davies-Bouldin |   Inertia |
|:---------|:-------------|:---------------------|:-------------------------|-------------:|-------------:|-----------------:|----------:|
| Varian 1 | Anggota 1    | Metode Elbow         | titik siku kurva inertia |            5 |       0.2437 |           1.2454 |    140380 |
| Varian 2 | Anggota 2    | Silhouette Score     | nilai tertinggi          |            2 |       0.4895 |           0.8304 |    243936 |
| Varian 3 | Anggota 3    | Davies-Bouldin Index | nilai terendah           |            2 |       0.4895 |           0.8304 |    243936 |

**k yang dipakai untuk model final: 5** (ditetapkan kelompok lewat K_KELOMPOK (usulan otomatis: 2)).

> Kolom Inertia tidak dibandingkan antarbaris dengan k berbeda, karena inertia selalu turun ketika k bertambah.
