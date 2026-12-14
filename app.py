import sys
from pathlib import Path

import altair as alt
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
from kelapa_core import URUTAN_BAND, hitung_fitur, keputusan, klasifikasi_citra, matriks, proba_3kelas  # noqa: E402

ASSETS = BASE / 'assets'
MODEL_PATH = BASE / 'model_kelapa.joblib'
SAMPLE_PATH = BASE / 'contoh_potongan_citra.tif'
MAKS_PIKSEL = 4_000_000

# Warna data: konsisten di peta, grafik, kartu, dan legenda
C_PADAT, C_JARANG, C_BUKAN = '#006400', '#F59E0B', '#D5DEDC'
NAMA_UI = {1: 'Bukan kelapa', 2: 'Kelapa padat', 3: 'Kelapa jarang'}
WARNA_UI = {1: C_BUKAN, 2: C_PADAT, 3: C_JARANG}
ALGO_NAMA = {'RF': 'Random Forest', 'SVM': 'Support Vector Machine'}

st.set_page_config(page_title='Peta Kelapa Sultra 2025', page_icon='🥥', layout='wide',
                   initial_sidebar_state='collapsed')

# lebar penuh: kompatibel dengan versi Streamlit lama dan baru
_VER = tuple(int(x) for x in st.__version__.split('.')[:2])
FULL = {'width': 'stretch'} if _VER >= (1, 50) else {'use_container_width': True}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root{--ink:#12303A;--muted:#5B7078;--line:#D6E1DF;--bg:#F2F6F6;--card:#FFFFFF;
      --primary:#0B6477;--padat:#006400;--jarang:#F59E0B;--bukan:#D5DEDC}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, .stApp td, .stApp th{font-family:'Plus Jakarta Sans',system-ui,-apple-system,'Segoe UI',sans-serif}
#MainMenu, footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1180px;padding-top:2.2rem;padding-bottom:4rem}

/* header */
.hdr{display:flex;flex-wrap:wrap;gap:1rem 2rem;align-items:flex-end;justify-content:space-between;margin-bottom:1.2rem}
.hdr h1{font-size:clamp(1.7rem,3vw,2.35rem);font-weight:800;letter-spacing:-.025em;line-height:1.12;margin:0 0 .45rem;color:var(--ink)}
.hdr p{margin:0;color:var(--muted);font-size:1rem;max-width:46ch;line-height:1.5}
.key{display:flex;flex-wrap:wrap;gap:.5rem}
.chip{display:inline-flex;align-items:center;gap:.5rem;padding:.38rem .8rem;border:1px solid var(--line);
      border-radius:999px;background:var(--card);font-size:.84rem;font-weight:600;color:var(--ink)}
.chip i{width:.75rem;height:.75rem;border-radius:3px;display:inline-block}

/* tab */
.stTabs [data-baseweb="tab-list"]{gap:.25rem;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{height:3rem;padding:0 1rem;font-weight:600;color:var(--muted)}
.stTabs [aria-selected="true"]{color:var(--primary)}
.stTabs [data-baseweb="tab-highlight"]{background:var(--primary);height:3px}
.stTabs [data-baseweb="tab-panel"]{padding-top:1.4rem}

/* panel */
[class*="st-key-panel"]{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:1.1rem 1.2rem}
h3.sec{font-size:1.08rem;font-weight:700;margin:0 0 .15rem;color:var(--ink);letter-spacing:-.01em}
p.sub{color:var(--muted);font-size:.9rem;margin:0 0 .8rem;line-height:1.45}

/* kpi */
.kpis{display:grid;grid-template-columns:1.5fr 1fr 1fr;gap:.9rem;margin-bottom:1.1rem}
@media (max-width:760px){.kpis{grid-template-columns:1fr}}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:1rem 1.2rem}
.kpi-l{font-size:.86rem;color:var(--muted);font-weight:600;margin-bottom:.3rem}
.kpi-v{font-size:2rem;font-weight:800;letter-spacing:-.02em;line-height:1.1;font-variant-numeric:tabular-nums}
.kpi-v small{font-size:.95rem;font-weight:600;color:var(--muted);margin-left:.25rem}
.kpi-s{font-size:.84rem;color:var(--muted);margin-top:.45rem;line-height:1.4}
.share{display:flex;height:10px;border-radius:5px;overflow:hidden;margin-top:.8rem;background:var(--bukan)}
.share span{display:block;height:100%}
.legend-s{display:flex;gap:1rem;margin-top:.5rem;font-size:.82rem;color:var(--muted);flex-wrap:wrap}
.legend-s b{color:var(--ink);font-weight:700}
.legend-s i{display:inline-block;width:.65rem;height:.65rem;border-radius:3px;margin-right:.35rem}

/* hasil prediksi */
.res{border:1px solid var(--line);border-left:6px solid var(--c);border-radius:14px;background:var(--card);padding:1.1rem 1.3rem}
.res-k{font-size:.86rem;color:var(--muted);font-weight:600}
.res-v{font-size:1.9rem;font-weight:800;letter-spacing:-.02em;margin:.15rem 0 .2rem}
.res-s{font-size:.92rem;color:var(--muted);margin-bottom:1rem}
.pb{display:grid;grid-template-columns:7.5rem 1fr 3.2rem;align-items:center;gap:.7rem;margin:.45rem 0;font-size:.88rem;font-weight:600}
.pb .tr{height:9px;background:#EDF2F1;border-radius:5px;overflow:hidden}
.pb .fl{height:100%;border-radius:5px}
.pb .n{text-align:right;font-variant-numeric:tabular-nums;color:var(--muted)}
.mini{display:grid;grid-template-columns:repeat(4,1fr);gap:.6rem;margin-top:.9rem}
@media (max-width:760px){.mini{grid-template-columns:repeat(2,1fr)}}
.mini div{background:var(--bg);border-radius:10px;padding:.6rem .75rem}
.mini span{display:block;font-size:.78rem;color:var(--muted);font-weight:600}
.mini b{font-size:1.05rem;font-variant-numeric:tabular-nums}

/* kosong */
.empty{border:1.5px dashed #A9BDBB;border-radius:14px;padding:2.2rem 1.4rem;text-align:center;color:var(--muted);background:#F8FBFA}
.empty b{display:block;color:var(--ink);font-size:1rem;margin-bottom:.3rem}
.empty span{font-size:.92rem;line-height:1.5}

/* langkah & fakta */
ol.steps{list-style:none;counter-reset:s;padding:0;margin:0}
ol.steps li{counter-increment:s;position:relative;padding:0 0 1rem 2.6rem;line-height:1.5;font-size:.95rem}
ol.steps li::before{content:counter(s);position:absolute;left:0;top:0;width:1.8rem;height:1.8rem;border-radius:50%;
  background:var(--primary);color:#fff;font-weight:700;font-size:.85rem;display:flex;align-items:center;justify-content:center}
ol.steps li::after{content:"";position:absolute;left:.88rem;top:1.9rem;bottom:.1rem;width:2px;background:var(--line)}
ol.steps li:last-child::after{display:none}
ol.steps b{display:block;font-weight:700}
ol.steps span{color:var(--muted)}
dl.facts{margin:0;display:grid;grid-template-columns:auto 1fr;gap:.55rem 1.2rem;font-size:.92rem}
dl.facts dt{color:var(--muted);font-weight:600}
dl.facts dd{margin:0;font-weight:700;text-align:right;font-variant-numeric:tabular-nums}
ul.lim{padding-left:1.1rem;margin:0;color:var(--ink);font-size:.93rem;line-height:1.6}

/* kontrol */
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600;padding:.5rem 1.1rem}
[data-testid="stFileUploaderDropzone"]{border:1.5px dashed #9DB5B3;background:#F8FBFA;border-radius:12px}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:var(--card)}
[data-testid="stImage"] img{border-radius:10px}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ pembantu umum
def fmt(x, d=0):
    """Format angka gaya Indonesia: 1.234.567,8"""
    return f'{x:,.{d}f}'.replace(',', '§').replace('.', ',').replace('§', '.')


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def judul(teks, sub=''):
    html(f'<h3 class="sec">{teks}</h3>' + (f'<p class="sub">{sub}</p>' if sub else ''))


def kosong(teks_tebal, teks):
    html(f'<div class="empty"><b>{teks_tebal}</b><span>{teks}</span></div>')


def kpi(label, nilai, satuan='', sub='', extra=''):
    s = f'<small>{satuan}</small>' if satuan else ''
    return (f'<div class="kpi"><div class="kpi-l">{label}</div><div class="kpi-v">{nilai}{s}</div>'
            f'{extra}<div class="kpi-s">{sub}</div></div>')


@st.cache_resource(show_spinner='Memuat model...')
def muat_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def muat_csv(nama):
    p = ASSETS / nama
    return pd.read_csv(p) if p.exists() else None


def baca_reflektansi(data: bytes):
    with MemoryFile(data) as mf, mf.open() as src:
        if src.count < 6:
            raise ValueError(f'File punya {src.count} band, butuh 6 band berurutan: {", ".join(URUTAN_BAND)}.')
        if src.width * src.height > MAKS_PIKSEL:
            raise ValueError(f'Ukuran {src.width}×{src.height} piksel melebihi batas {fmt(MAKS_PIKSEL)} piksel. Potong citra lebih kecil.')
        a = src.read(list(range(1, 7)), masked=True).filled(np.nan).astype('float32')
        prof = src.profile.copy()
        if src.crs and src.crs.is_projected:
            luas_ha, catatan = abs(src.res[0] * src.res[1]) / 10000, ''
        else:
            luas_ha, catatan = 0.01, 'Citra tidak memakai sistem koordinat terproyeksi, jadi luas dihitung dengan asumsi piksel 10 × 10 m.'
    ok = np.isfinite(a).all(0) & (a != 0).any(0)
    if not ok.any():
        raise ValueError('Tidak ada piksel valid. Periksa nilai nodata dan urutan band.')
    if np.nanmedian(a[3][ok]) > 2:
        a = a / 10000.0
    a[:, ~ok] = np.nan
    return a, prof, luas_ha, catatan


def peta_ke_gambar(peta):
    cmap = ListedColormap(['#FFFFFF', C_BUKAN, C_PADAT, C_JARANG])
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    ax.imshow(peta, cmap=cmap, vmin=0, vmax=3, interpolation='nearest')
    ax.axis('off')
    ax.legend(handles=[Patch(color=C_PADAT, label='Kelapa padat'), Patch(color=C_JARANG, label='Kelapa jarang'),
                       Patch(color=C_BUKAN, label='Bukan kelapa')], loc='upper center',
              bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout()
    return fig


def peta_ke_tiff(peta, prof):
    prof.update(count=1, dtype='uint8', nodata=0, compress='deflate')
    for k in ('photometric', 'blockxsize', 'blockysize', 'tiled', 'predictor'):
        prof.pop(k, None)
    with MemoryFile() as mf:
        with mf.open(**prof) as dst:
            dst.write(peta, 1)
            dst.write_colormap(1, {0: (0, 0, 0, 0), 1: (213, 222, 220, 255), 2: (0, 100, 0, 255), 3: (245, 158, 11, 255)})
        return mf.read()


def grafik_luas(luas):
    d = luas.sort_values('Total_kelapa_ha', ascending=False).head(15)
    urut = list(d['Kabupaten/Kota'])
    panjang = d.melt(id_vars='Kabupaten/Kota', value_vars=['Kelapa_padat_ha', 'Kelapa_jarang_ha'],
                     var_name='Kelas', value_name='Luas (ha)')
    panjang['Kelas'] = panjang.Kelas.map({'Kelapa_padat_ha': 'Padat', 'Kelapa_jarang_ha': 'Jarang'})
    return (alt.Chart(panjang).mark_bar(size=15, cornerRadiusEnd=3).encode(
        y=alt.Y('Kabupaten/Kota:N', sort=urut, title=None,
                axis=alt.Axis(domain=False, ticks=False, labelLimit=170, labelFontSize=12)),
        x=alt.X('Luas (ha):Q', title='Luas (hektare)', axis=alt.Axis(format=',.0f', gridColor='#E3ECEA', labelFontSize=11)),
        color=alt.Color('Kelas:N', scale=alt.Scale(domain=['Padat', 'Jarang'], range=[C_PADAT, C_JARANG]),
                        legend=alt.Legend(orient='bottom', title=None, symbolType='square')),
        tooltip=['Kabupaten/Kota', 'Kelas', alt.Tooltip('Luas (ha):Q', format=',.0f')])
        .properties(height=max(120, 28 * len(urut) + 50)).configure_view(strokeWidth=0))


# ------------------------------------------------------------------ muat model
if not MODEL_PATH.exists():
    st.error('Berkas `model_kelapa.joblib` belum ada di folder aplikasi. Jalankan sel ekspor di notebook, '
             'lalu salin berkas tersebut ke folder yang sama dengan `app.py`.')
    st.stop()
B = muat_model()
nama_algo = ALGO_NAMA.get(B['algo'], B['algo'])

# ------------------------------------------------------------------ header
html(f"""
<div class="hdr">
  <div>
    <h1>Peta kelapa Sulawesi Tenggara 2025</h1>
    <p>Sebaran kelapa padat dan jarang dari citra Sentinel-2, dipetakan dengan {nama_algo}.</p>
  </div>
  <div class="key">
    <span class="chip"><i style="background:{C_PADAT}"></i>Kelapa padat</span>
    <span class="chip"><i style="background:{C_JARANG}"></i>Kelapa jarang</span>
    <span class="chip"><i style="background:{C_BUKAN}"></i>Bukan kelapa</span>
  </div>
</div>
""")

tab_hasil, tab_citra, tab_piksel, tab_model = st.tabs(
    ['Peta dan luas', 'Klasifikasi citra', 'Uji satu piksel', 'Model dan metode'])

# ================================================================== TAB 1
with tab_hasil:
    luas, metode = muat_csv('luas_kelapa_per_kabupaten.csv'), muat_csv('perbandingan_metode.csv')

    if luas is not None:
        total, padat, jarang = luas.Total_kelapa_ha.sum(), luas.Kelapa_padat_ha.sum(), luas.Kelapa_jarang_ha.sum()
        pp = padat / total * 100 if total else 0
        top = luas.sort_values('Total_kelapa_ha', ascending=False).iloc[0]
        share = (f'<div class="share"><span style="width:{pp:.1f}%;background:{C_PADAT}"></span>'
                 f'<span style="width:{100-pp:.1f}%;background:{C_JARANG}"></span></div>'
                 f'<div class="legend-s"><span><i style="background:{C_PADAT}"></i>Padat <b>{fmt(padat)} ha</b></span>'
                 f'<span><i style="background:{C_JARANG}"></i>Jarang <b>{fmt(jarang)} ha</b></span></div>')
        t1 = kpi('Total kelapa terpetakan', fmt(total), 'ha', extra=share)
        t2 = kpi('Luas terbesar', top['Kabupaten/Kota'], '', f"{fmt(top.Total_kelapa_ha)} ha, {fmt(top.Total_kelapa_ha/total*100,1)}% dari total")
        ba = None
        if metode is not None and 'Balanced_Acc' in metode:
            kolom_nama = metode.columns[0]
            cocok = metode[metode[kolom_nama] == B['nama_model']]
            ba = float(cocok.Balanced_Acc.iloc[0]) if len(cocok) else None
        t3 = kpi('Akurasi seimbang model', fmt(ba * 100, 1) if ba is not None else '-', '%' if ba is not None else '',
                 'Validasi silang spasial: poligon berdekatan tidak dipakai untuk melatih dan menguji sekaligus.')
        html(f'<div class="kpis">{t1}{t2}{t3}</div>')

    kiri, kanan = st.columns([3, 2], gap='medium')
    with kiri:
        with st.container(key='panel_peta'):
            judul('Sebaran kelapa seluruh provinsi', 'Hasil klasifikasi mosaik Sentinel-2 2025 dengan filter elevasi dan batas kabupaten.')
            if (ASSETS / 'Peta_Kelapa.png').exists():
                st.image(str(ASSETS / 'Peta_Kelapa.png'), **FULL)
            else:
                kosong('Peta belum tersedia', 'Jalankan sel ekspor di notebook agar <code>assets/Peta_Kelapa.png</code> terbentuk.')
    with kanan:
        with st.container(key='panel_luas'):
            judul('Luas per kabupaten/kota', 'Lima belas wilayah dengan kelapa terluas.')
            if luas is not None:
                st.altair_chart(grafik_luas(luas), **FULL)
                with st.expander('Tabel lengkap'):
                    st.dataframe(luas.round(1), hide_index=True, **FULL)
                st.download_button('Unduh tabel luas (CSV)', luas.to_csv(index=False), 'luas_kelapa_per_kabupaten.csv',
                                   'text/csv', **FULL)
            else:
                kosong('Tabel luas belum tersedia', 'Berkas <code>assets/luas_kelapa_per_kabupaten.csv</code> tidak ditemukan.')

    st.write('')
    with st.container(key='panel_eval'):
        judul('Seberapa andal modelnya', 'Perbandingan metode pada sampel poligon. Nilai mendekati 1 berarti lebih baik.')
        e1, e2 = st.columns([3, 2], gap='large')
        with e1:
            if metode is not None:
                cfg = {c: st.column_config.ProgressColumn(c.replace('_', ' '), min_value=0, max_value=1, format='%.3f')
                       for c in ['F1_kelapa', 'Balanced_Acc', 'Kappa'] if c in metode}
                tampil = metode[[metode.columns[0]] + [c for c in ['F1_kelapa', 'Balanced_Acc', 'Kappa'] if c in metode]]
                st.dataframe(tampil.rename(columns={metode.columns[0]: 'Metode'}), hide_index=True,
                             column_config=cfg, **FULL)
        with e2:
            if (ASSETS / 'confusion_matrix_RF_SVM.png').exists():
                st.image(str(ASSETS / 'confusion_matrix_RF_SVM.png'), caption='Confusion matrix RF dan SVM', **FULL)
        with st.expander('Ciri yang paling berpengaruh dan sebaran indeks'):
            g1, g2 = st.columns(2)
            if (ASSETS / 'kepentingan_fitur.png').exists():
                g1.image(str(ASSETS / 'kepentingan_fitur.png'), caption='Kepentingan ciri Random Forest', **FULL)
            if (ASSETS / 'boxplot_cvi.png').exists():
                g2.image(str(ASSETS / 'boxplot_cvi.png'), caption='Sebaran CVI dan NDVI per kelas', **FULL)

# ================================================================== TAB 2
with tab_citra:
    kiri, kanan = st.columns([2, 3], gap='medium')
    with kiri:
        with st.container(key='panel_input'):
            judul('Citra yang ingin diklasifikasi',
                  f'GeoTIFF 6 band berurutan {", ".join(URUTAN_BAND)}, reflektansi 0 sampai 1 atau DN × 10.000. '
                  f'Maksimal {fmt(MAKS_PIKSEL)} piksel.')
            up = st.file_uploader('Berkas GeoTIFF', type=['tif', 'tiff'], label_visibility='collapsed')
            pakai_contoh = False
            if SAMPLE_PATH.exists():
                pakai_contoh = st.toggle('Pakai citra contoh (300 × 300 piksel)', disabled=up is not None)
            sumber = (up.getvalue(), up.name) if up else ((SAMPLE_PATH.read_bytes(), 'Citra contoh') if pakai_contoh else None)
            jalan = st.button('Klasifikasikan citra', type='primary', disabled=sumber is None, **FULL)
            st.caption('Filter elevasi dan batas kabupaten tidak dipakai di sini karena hanya ada 6 band spektral.')

    if jalan and sumber:
        try:
            refl, prof, luas_px, catatan = baca_reflektansi(sumber[0])
            bar = st.progress(0.0, text='Mengklasifikasi piksel kandidat...')
            peta, _ = klasifikasi_citra(refl, B, progress=lambda x: bar.progress(x, text='Mengklasifikasi piksel kandidat...'))
            bar.empty()
            st.session_state['hasil'] = dict(peta=peta, prof=prof, luas_px=luas_px, catatan=catatan, nama=sumber[1])
        except Exception as e:
            st.session_state.pop('hasil', None)
            st.error(str(e))

    with kanan:
        h = st.session_state.get('hasil')
        if not h:
            kosong('Hasil akan muncul di sini', 'Unggah citra atau aktifkan citra contoh, lalu pilih Klasifikasikan citra.')
        else:
            peta, lp = h['peta'], h['luas_px']
            ha_padat, ha_jarang = (peta == 2).sum() * lp, (peta == 3).sum() * lp
            tot = ha_padat + ha_jarang
            pp = ha_padat / tot * 100 if tot else 0
            share = (f'<div class="share"><span style="width:{pp:.1f}%;background:{C_PADAT}"></span>'
                     f'<span style="width:{100-pp:.1f}%;background:{C_JARANG}"></span></div>'
                     f'<div class="legend-s"><span><i style="background:{C_PADAT}"></i>Padat <b>{fmt(ha_padat,1)} ha</b></span>'
                     f'<span><i style="background:{C_JARANG}"></i>Jarang <b>{fmt(ha_jarang,1)} ha</b></span></div>') if tot else ''
            html(kpi(f"Kelapa pada {h['nama']}", fmt(tot, 1), 'ha',
                     '' if tot else 'Tidak ada piksel kelapa terdeteksi pada citra ini.', share))
            if h['catatan']:
                st.warning(h['catatan'])
            with st.container(key='panel_hasil'):
                fig = peta_ke_gambar(peta)
                st.pyplot(fig, **FULL); plt.close(fig)
            st.download_button('Unduh peta hasil (GeoTIFF)', peta_ke_tiff(peta, h['prof']), 'peta_kelapa_hasil.tif',
                               'image/tiff', **FULL)

# ================================================================== TAB 3
with tab_piksel:
    kiri, kanan = st.columns([2, 3], gap='medium')
    CONTOH = {'Vegetasi rapat': (0.02, 0.05, 0.03, 0.35, 0.18, 0.08),
              'Lahan terbuka': (0.08, 0.11, 0.13, 0.20, 0.30, 0.25),
              'Air': (0.05, 0.07, 0.05, 0.03, 0.01, 0.005)}
    with kiri:
        with st.container(key='panel_piksel'):
            judul('Reflektansi satu piksel', 'Pilih contoh nilai atau ketik sendiri. Hasil berubah otomatis.')
            pilih = st.radio('Contoh nilai', list(CONTOH), horizontal=True, label_visibility='collapsed')
            nilai = []
            for baris in (URUTAN_BAND[:3], URUTAN_BAND[3:]):
                cols = st.columns(3)
                for col, b in zip(cols, baris):
                    v = CONTOH[pilih][URUTAN_BAND.index(b)]
                    nilai.append(col.number_input(b, 0.0, 1.0, float(v), 0.005, format='%.3f', key=f'{pilih}_{b}'))
            st.caption('Ciri tekstur 5 × 5 dihitung dengan mengandaikan sekitar piksel seragam.')

    with kanan:
        refl = np.tile(np.array(nilai, 'float32')[:, None, None], (1, 5, 5))
        f, _ = hitung_fitur(refl)
        ndvi, mndwi = float(f['NDVI'][2, 2]), float(f['MNDWI'][2, 2])
        lolos = ndvi >= B['ndvi_min'] and mndwi < 0
        m = np.zeros((5, 5), bool); m[2, 2] = True
        P = proba_3kelas(B, matriks(f, m, B['kolom']))
        kelas = int(keputusan(P, B['ambang'])[0]) if lolos else 1
        pk = float(P[0, 1] + P[0, 2])

        baris_prob = ''.join(
            f'<div class="pb"><span>{NAMA_UI[k]}</span><div class="tr"><div class="fl" style="width:{P[0,k-1]*100:.1f}%;background:{WARNA_UI[k]}"></div></div>'
            f'<span class="n">{fmt(P[0,k-1]*100,1)}%</span></div>' for k in (2, 3, 1))
        html(f"""
<div class="res" style="--c:{WARNA_UI[kelas]}">
  <div class="res-k">Hasil prediksi</div>
  <div class="res-v">{NAMA_UI[kelas]}</div>
  <div class="res-s">Peluang kelapa {fmt(pk*100,1)}%, ambang keputusan {fmt(B['ambang']*100)}%.</div>
  {baris_prob}
  <div class="mini">
    <div><span>NDVI</span><b>{fmt(ndvi,3)}</b></div>
    <div><span>MNDWI</span><b>{fmt(mndwi,3)}</b></div>
    <div><span>CVI padat</span><b>{fmt(float(f['CVI_padat'][2,2]),2)}</b></div>
    <div><span>CVI jarang</span><b>{fmt(float(f['CVI_jarang'][2,2]),2)}</b></div>
  </div>
</div>""")
        if not lolos:
            st.info(f"Piksel ini tidak lolos segmentasi (perlu NDVI minimal {fmt(B['ndvi_min'],2)} dan MNDWI di bawah 0), "
                    "jadi otomatis dikelompokkan sebagai bukan kelapa. Peluang di atas hanya dari model.")

# ================================================================== TAB 4
with tab_model:
    kiri, kanan = st.columns([3, 2], gap='medium')
    with kiri:
        with st.container(key='panel_alur'):
            judul('Alur pengolahan citra', 'Empat tahap yang sama dengan notebook.')
            html(f"""
<ol class="steps">
  <li><b>Praproses</b><span>Reflektansi Sentinel-2 (B2, B3, B4, B8, B11, B12), indeks spektral, dan Coconut Vegetation Index.</span></li>
  <li><b>Segmentasi</b><span>Multi-ambang: NDVI minimal {fmt(B['ndvi_min'],2)}, MNDWI di bawah 0, dan elevasi maksimal 700 m pada peta provinsi.</span></li>
  <li><b>Penyempurnaan</b><span>Filter komponen terhubung membuang gumpalan kurang dari {B['mmu_pixel']} piksel.</span></li>
  <li><b>Ciri dan klasifikasi</b><span>Ciri spektral dan tekstur masuk ke {nama_algo}, menghasilkan kelas bukan kelapa, padat, atau jarang.</span></li>
</ol>""")
        with st.container(key='panel_batas'):
            judul('Keterbatasan')
            html("""<ul class="lim">
<li>Peta provinsi dibuat di notebook dari seluruh mosaik, DEM, dan batas kabupaten. Aplikasi ini menampilkan hasilnya dan mengklasifikasi potongan citra kecil.</li>
<li>Akurasi berasal dari validasi silang spasial pada poligon sampel, bukan survei lapangan independen.</li>
<li>Klasifikasi citra unggahan tidak memakai filter elevasi.</li></ul>""")
    with kanan:
        with st.container(key='panel_fakta'):
            judul('Model yang dipakai')
            html(f"""<dl class="facts">
<dt>Algoritma</dt><dd>{nama_algo}</dd>
<dt>Konfigurasi</dt><dd>{B['nama_model']}</dd>
<dt>Jumlah ciri</dt><dd>{len(B['kolom'])}</dd>
<dt>Ambang peluang kelapa</dt><dd>{fmt(B['ambang'],2)}</dd>
<dt>NDVI minimal kandidat</dt><dd>{fmt(B['ndvi_min'],2)}</dd>
<dt>Luas minimal gumpalan</dt><dd>{B['mmu_pixel']} piksel</dd>
<dt>scikit-learn</dt><dd>{B.get('sklearn_version', '-')}</dd></dl>""")
            with st.expander('Daftar ciri'):
                st.write(', '.join(B['kolom']))
        with st.container(key='panel_acuan'):
            judul('Acuan')
            st.markdown('Malangis, Blanco & Tamondong (2026). *Coconut Vegetation Indices (CVIs)*. '
                        'ISPRS Annals X-5/W4-2025, 323–330. '
                        '[doi.org/10.5194/isprs-annals-X-5-W4-2025-323-2026](https://doi.org/10.5194/isprs-annals-X-5-W4-2025-323-2026)')
