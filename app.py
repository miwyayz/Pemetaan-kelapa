import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.io import MemoryFile

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
from kelapa_core import (NAMA, URUTAN_BAND, WARNA, hitung_fitur, keputusan,  # noqa: E402
                         klasifikasi_citra, matriks, proba_3kelas)

ASSETS = BASE / 'assets'
MODEL_PATH = BASE / 'model_kelapa.joblib'
MAKS_PIKSEL = 4_000_000          # batas ukuran citra unggahan (menjaga memori server)

st.set_page_config(page_title='Pemetaan Kelapa Sultra 2025', page_icon='🥥', layout='wide')


@st.cache_resource(show_spinner='Memuat model...')
def muat_model():
    return joblib.load(MODEL_PATH)


def tampil_gambar(nama, keterangan):
    p = ASSETS / nama
    if p.exists():
        st.image(str(p), caption=keterangan, use_container_width=True)
    else:
        st.info(f'`assets/{nama}` belum ada.')


def baca_reflektansi(data: bytes):
    """Baca GeoTIFF 6 band -> (refl float32 0-1, profil sumber, luas piksel ha, catatan)."""
    with MemoryFile(data) as mf, mf.open() as src:
        if src.count < 6:
            raise ValueError(f'Butuh minimal 6 band ({", ".join(URUTAN_BAND)}), file ini hanya {src.count} band.')
        if src.width * src.height > MAKS_PIKSEL:
            raise ValueError(f'Citra {src.width}x{src.height} terlalu besar (maks {MAKS_PIKSEL:,} piksel). Potong dulu.')
        a = src.read(list(range(1, 7)), masked=True).filled(np.nan).astype('float32')
        prof = src.profile.copy()
        if src.crs and src.crs.is_projected:
            luas_ha, catatan = abs(src.res[0] * src.res[1]) / 10000, ''
        else:
            luas_ha, catatan = 0.01, 'CRS bukan terproyeksi: luas dihitung dengan asumsi piksel 10 m x 10 m.'
    ok = np.isfinite(a).all(0) & (a != 0).any(0)
    if not ok.any():
        raise ValueError('Tidak ada piksel valid.')
    if np.nanmedian(a[3][ok]) > 2:       # sama dengan notebook: DN -> reflektansi
        a = a / 10000.0
    a[:, ~ok] = np.nan
    return a, prof, luas_ha, catatan


def peta_ke_gambar(peta, judul):
    cmap = ListedColormap([WARNA[i] for i in range(4)])
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(peta, cmap=cmap, vmin=0, vmax=3, interpolation='nearest')
    ax.set_title(judul); ax.axis('off')
    ax.legend(handles=[Patch(color=WARNA[2], label=NAMA[2]), Patch(color=WARNA[3], label=NAMA[3]),
                       Patch(color=WARNA[1], label=NAMA[1])], loc='lower left')
    fig.tight_layout()
    return fig


def peta_ke_tiff(peta, prof):
    prof.update(count=1, dtype='uint8', nodata=0, compress='deflate')
    for k in ('photometric', 'blockxsize', 'blockysize', 'tiled', 'predictor'):
        prof.pop(k, None)
    with MemoryFile() as mf:
        with mf.open(**prof) as dst:
            dst.write(peta, 1)
            dst.write_colormap(1, {0: (0, 0, 0, 0), 1: (225, 225, 225, 255), 2: (0, 100, 0, 255), 3: (255, 165, 0, 255)})
        return mf.read()


if not MODEL_PATH.exists():
    st.error('`model_kelapa.joblib` tidak ditemukan. Jalankan sel ekspor di notebook, lalu letakkan file di folder yang sama dengan app.py.')
    st.stop()

B = muat_model()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header('Model')
    st.write(f"**{B['nama_model']}**")
    st.metric('Ambang P(kelapa)', f"{B['ambang']:.2f}")
    st.write(f"Jumlah ciri: **{len(B['kolom'])}**")
    st.caption(f"NDVI minimum kandidat: {B['ndvi_min']} · MMU: {B['mmu_pixel']} piksel · scikit-learn {B.get('sklearn_version', '?')}")
    with st.expander('Daftar ciri'):
        st.write(', '.join(B['kolom']))

st.title('🥥 Pemetaan Sebaran Kelapa Sulawesi Tenggara 2025')
st.caption('Sentinel-2 · Coconut Vegetation Indices (Malangis, Blanco & Tamondong, 2026) · Random Forest / SVM')

tab_hasil, tab_citra, tab_manual, tab_tentang = st.tabs(
    ['📊 Hasil pemetaan', '🛰️ Klasifikasi citra baru', '🔢 Uji satu piksel', 'ℹ️ Tentang'])

# ------------------------------------------------------------------ tab 1
with tab_hasil:
    tampil_gambar('Peta_Kelapa.png', 'Peta sebaran kelapa Sulawesi Tenggara 2025 (seluruh provinsi)')
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Luas per kabupaten/kota')
        p = ASSETS / 'luas_kelapa_per_kabupaten.csv'
        if p.exists():
            luas = pd.read_csv(p)
            m1, m2, m3 = st.columns(3)
            m1.metric('Total (ha)', f"{luas.Total_kelapa_ha.sum():,.0f}")
            m2.metric('Padat (ha)', f"{luas.Kelapa_padat_ha.sum():,.0f}")
            m3.metric('Jarang (ha)', f"{luas.Kelapa_jarang_ha.sum():,.0f}")
            st.bar_chart(luas.set_index('Kabupaten/Kota')[['Kelapa_padat_ha', 'Kelapa_jarang_ha']],
                         color=['#006400', '#ffa500'], horizontal=True)
            st.dataframe(luas.round(1), hide_index=True, use_container_width=True)
            st.download_button('⬇️ Unduh tabel luas (CSV)', luas.to_csv(index=False), 'luas_kelapa_per_kabupaten.csv')
        else:
            st.info('`assets/luas_kelapa_per_kabupaten.csv` belum ada.')
    with c2:
        st.subheader('Evaluasi model')
        p = ASSETS / 'perbandingan_metode.csv'
        if p.exists():
            st.dataframe(pd.read_csv(p).round(3), hide_index=True, use_container_width=True)
        tampil_gambar('confusion_matrix_RF_SVM.png', 'Confusion matrix (validasi silang spasial)')
    c3, c4 = st.columns(2)
    with c3:
        tampil_gambar('kepentingan_fitur.png', 'Kepentingan ciri Random Forest')
    with c4:
        tampil_gambar('boxplot_cvi.png', 'Sebaran CVI dan NDVI per kelas')

# ------------------------------------------------------------------ tab 2
with tab_citra:
    st.write(f'Unggah GeoTIFF **6 band** berurutan **{", ".join(URUTAN_BAND)}** (reflektansi 0–1 atau DN ×10.000, '
             f'maks {MAKS_PIKSEL:,} piksel). Citra diproses dengan alur yang sama seperti notebook.')
    st.caption('Catatan: mask elevasi (DEM) dan batas kabupaten tidak dipakai di sini karena aplikasi hanya menerima 6 band.')
    up = st.file_uploader('GeoTIFF Sentinel-2', type=['tif', 'tiff'])
    if up is not None and st.button('Jalankan klasifikasi', type='primary'):
        try:
            refl, prof, luas_px, catatan = baca_reflektansi(up.getvalue())
            bar = st.progress(0.0, text='Mengklasifikasi piksel kandidat...')
            peta, prob = klasifikasi_citra(refl, B, progress=lambda x: bar.progress(x))
            bar.empty()
            st.session_state['hasil'] = dict(peta=peta, prof=prof, luas_px=luas_px, catatan=catatan, nama=up.name)
        except Exception as e:
            st.session_state.pop('hasil', None)
            st.error(str(e))

    h = st.session_state.get('hasil')
    if h:
        peta, luas_px = h['peta'], h['luas_px']
        if h['catatan']:
            st.warning(h['catatan'])
        a, b, c = st.columns(3)
        a.metric('Kelapa padat (ha)', f"{(peta == 2).sum() * luas_px:,.1f}")
        b.metric('Kelapa jarang (ha)', f"{(peta == 3).sum() * luas_px:,.1f}")
        c.metric('Total kelapa (ha)', f"{np.isin(peta, [2, 3]).sum() * luas_px:,.1f}")
        fig = peta_ke_gambar(peta, f"Hasil klasifikasi: {h['nama']}")
        st.pyplot(fig); plt.close(fig)
        st.download_button('⬇️ Unduh peta hasil (GeoTIFF)', peta_ke_tiff(peta, h['prof']),
                           'peta_kelapa_hasil.tif', 'image/tiff')

# ------------------------------------------------------------------ tab 3
with tab_manual:
    st.write('Masukkan reflektansi permukaan (0–1) satu piksel. Ciri tekstur 5×5 dihitung dengan mengandaikan '
             'sekitar piksel homogen (simpangan baku = 0).')
    CONTOH = {'Isian awal (manual)': (0.03, 0.06, 0.04, 0.30, 0.20, 0.10),
              'Contoh vegetasi rapat': (0.02, 0.05, 0.03, 0.35, 0.18, 0.08),
              'Contoh air': (0.05, 0.07, 0.05, 0.03, 0.01, 0.005)}
    pilih = st.selectbox('Nilai awal', list(CONTOH))
    cols = st.columns(6)
    nilai = [col.number_input(b, 0.0, 1.0, float(v), 0.005, format='%.4f', key=f'{pilih}_{b}')
             for col, b, v in zip(cols, URUTAN_BAND, CONTOH[pilih])]
    if st.button('Prediksi piksel', type='primary'):
        refl = np.tile(np.array(nilai, 'float32')[:, None, None], (1, 5, 5))
        f, valid = hitung_fitur(refl)
        ndvi, mndwi = float(f['NDVI'][2, 2]), float(f['MNDWI'][2, 2])
        ok = ndvi >= B['ndvi_min'] and mndwi < 0
        c1, c2, c3 = st.columns(3)
        c1.metric('NDVI', f'{ndvi:.3f}'); c2.metric('MNDWI', f'{mndwi:.3f}')
        c3.metric('CVI padat / jarang', f"{float(f['CVI_padat'][2, 2]):.2f} / {float(f['CVI_jarang'][2, 2]):.2f}")
        if not ok:
            st.warning(f"Tidak lolos segmentasi (butuh NDVI ≥ {B['ndvi_min']} dan MNDWI < 0) → otomatis **Non-Kelapa**.")
        m = np.zeros((5, 5), bool); m[2, 2] = True
        P = proba_3kelas(B, matriks(f, m, B['kolom']))
        kelas = int(keputusan(P, B['ambang'])[0]) if ok else 1
        st.success(f'Prediksi: **{NAMA[kelas]}**  (P kelapa = {P[0, 1] + P[0, 2]:.1%}, ambang {B["ambang"]:.2f})')
        st.bar_chart(pd.Series({NAMA[i + 1]: float(P[0, i]) for i in range(3)}, name='Probabilitas'))

# ------------------------------------------------------------------ tab 4
with tab_tentang:
    st.markdown(f"""
**Alur pengolahan citra digital**
1. **Praproses**: reflektansi Sentinel-2 (B2, B3, B4, B8, B11, B12), indeks spektral, CVI.
2. **Segmentasi**: multi-ambang NDVI ≥ {B['ndvi_min']}, MNDWI < 0 (dan elevasi ≤ 700 m pada peta provinsi).
3. **Penyempurnaan**: *sieve* (komponen terhubung < {B['mmu_pixel']} piksel dibuang).
4. **Ciri & klasifikasi**: ciri spektral + tekstur → **{B['algo']}** → kelas Non-Kelapa / Padat / Jarang.

**Keterbatasan**
- Peta provinsi dibuat di notebook memakai seluruh mosaik, DEM, dan batas kabupaten; aplikasi ini hanya menampilkan hasilnya
  dan mengklasifikasi potongan citra kecil.
- Akurasi berasal dari validasi silang spasial pada sampel poligon, bukan survei lapangan independen.
- Tidak ada filter elevasi pada klasifikasi citra unggahan.

**Acuan**: Malangis, Blanco & Tamondong (2026), *Coconut Vegetation Indices (CVIs)*, ISPRS Annals X-5/W4-2025, 323–330.
""")
