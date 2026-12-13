# Aplikasi Streamlit: Pemetaan Kelapa Sultra 2025

Struktur repo GitHub:

```
streamlit_kelapa/
├── app.py
├── kelapa_core.py
├── svm_kelapa.py
├── requirements.txt          # dibuat sel ekspor (versi scikit-learn harus sama dengan Colab)
├── model_kelapa.joblib       # dibuat sel ekspor
├── contoh_potongan_citra.tif # dibuat sel ekspor (untuk uji unggah)
└── assets/                   # dibuat sel ekspor (peta, tabel luas, evaluasi)
```

Jalankan lokal: `pip install -r requirements.txt && streamlit run app.py`
