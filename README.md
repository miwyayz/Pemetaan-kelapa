# 🥥 Peta Kelapa Sulawesi Tenggara 2025

Aplikasi web untuk menampilkan dan menguji hasil pemetaan sebaran **kelapa padat** dan **kelapa jarang** di Sulawesi Tenggara dari citra **Sentinel-2** tahun 2025. Klasifikasi memakai *Coconut Vegetation Indices* (CVI) dan algoritma Random Forest atau SVM, dibangun dengan [Streamlit](https://streamlit.io).

Proyek ini dibuat untuk UAS mata kuliah Pengolahan Citra Digital.

**Demo:** `https://pemetaan-kelapa.streamlit.app`

## Fitur

| Tab | Fungsi |
|---|---|
| **Peta dan luas** | Peta sebaran kelapa seluruh provinsi, total luas, luas per kabupaten/kota, dan evaluasi model. |
| **Klasifikasi citra** | Unggah GeoTIFF 6 band, klasifikasikan dengan alur yang sama seperti notebook, lalu unduh hasilnya sebagai GeoTIFF. |
| **Uji satu piksel** | Masukkan reflektansi satu piksel dan lihat kelas serta peluang prediksinya secara langsung. |
| **Model dan metode** | Ringkasan alur pengolahan, parameter model, keterbatasan, dan acuan. |

## Metode

Alur pengolahan mengikuti empat tahap pengolahan citra digital:

1. **Praproses**: reflektansi Sentinel-2 (B2, B3, B4, B8, B11, B12), indeks spektral, dan CVI.
2. **Segmentasi**: multi-ambang NDVI, MNDWI, dan elevasi untuk memilih piksel kandidat.
3. **Penyempurnaan**: filter komponen terhubung (*sieve*) untuk membuang gumpalan kecil.
4. **Ciri dan klasifikasi**: ciri spektral dan tekstur diklasifikasikan menjadi *bukan kelapa*, *kelapa padat*, atau *kelapa jarang*. Model terbaik dipilih dari perbandingan Random Forest dan SVM dengan validasi silang spasial.

Indeks CVI mengacu pada paper di bagian [Acuan](#acuan):

| Indeks | Rumus | Band |
|---|---|---|
| CVI padat | (NIR − SWIR1) / (SWIR1 − SWIR2) | B8, B11, B12 |
| CVI jarang | (NIR − Red) / (SWIR1 − SWIR2) | B8, B4, B11, B12 |

## Struktur repositori

```
.
├── app.py                      
├── kelapa_core.py              
├── svm_kelapa.py              
├── model_kelapa.joblib         
├── contoh_potongan_citra.tif   # citra contoh 300 × 300 piksel
├── assets/
|    ├── Peta_Kelapa.png
|    ├── boxplot_cvi.png
|    ├── confusion_matrix_RF_SVM.png
|    ├── kepentingan_fitur.png
|    ├── luas_kelapa_per_kabupaten.csv
|    └── perbandingan_metode.csv                     
├── .streamlit/
|   └──config.toml      
└── requirements.txt
```

## Format citra untuk klasifikasi

- GeoTIFF dengan minimal 6 band berurutan: **B2, B3, B4, B8, B11, B12**.
- Nilai berupa reflektansi (0 sampai 1) atau DN yang dikalikan 10.000. Aplikasi mendeteksinya otomatis.
- Maksimal 4.000.000 piksel per citra.
- Sebaiknya memakai sistem koordinat terproyeksi (misalnya UTM) agar luas dihitung benar. Jika tidak, aplikasi mengasumsikan piksel 10 × 10 m.

## Keterbatasan

- Peta provinsi dibuat di notebook dari seluruh mosaik, DEM, dan batas kabupaten. Aplikasi hanya menampilkan hasilnya dan mengklasifikasi potongan citra kecil.
- Klasifikasi citra yang diunggah tidak memakai filter elevasi dan batas kabupaten karena input hanya 6 band spektral.
- Akurasi berasal dari validasi silang spasial pada poligon sampel, bukan survei lapangan independen.
- Luas hasil pemetaan sebaiknya dibandingkan dengan data resmi BPS atau Dinas Perkebunan terbaru sebelum dipakai untuk keputusan.

## Sumber data

- Citra Sentinel-2: [Google Earth Engine]
- Elevasi: [Copernicus DEM 30 m](https://registry.opendata.aws/copernicus-dem/)
- Tutupan lahan: [ESA WorldCover 2021](https://registry.opendata.aws/esa-worldcover-vito/)
- Batas administrasi: [geoBoundaries](https://www.geoboundaries.org) dan GADM

## Acuan

Malangis, Blanco & Tamondong (2026). *Coconut Vegetation Indices (CVIs)*. ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial Information Sciences, X-5/W4-2025, 323–330. https://doi.org/10.5194/isprs-annals-X-5-W4-2025-323-2026
