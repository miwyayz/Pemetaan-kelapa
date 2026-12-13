"""Fungsi inti: replikasi persis praproses, ciri, segmentasi, dan klasifikasi dari notebook."""
import numpy as np
from scipy.ndimage import uniform_filter
from rasterio.features import sieve

NAMA = {1: 'Non-Kelapa', 2: 'Kelapa padat', 3: 'Kelapa jarang'}
WARNA = {0: '#ffffff', 1: '#d9d9d9', 2: '#006400', 3: '#ffa500'}
URUTAN_BAND = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12']


def bagi(a, b, eps=1e-6):
    return np.divide(a, b, out=np.full(a.shape, np.nan, 'float32'), where=np.abs(b) > eps)


def statistik_lokal(x, valid, k=5):
    """Rata-rata & simpangan baku jendela k x k, mengabaikan piksel tak valid."""
    v = valid.astype('float64')
    x0 = np.where(valid, np.nan_to_num(x), 0).astype('float64')
    n = np.maximum(uniform_filter(v, k), 1e-9)
    m = uniform_filter(x0, k) / n
    m2 = uniform_filter(x0 * x0, k) / n
    return m.astype('float32'), np.sqrt(np.maximum(m2 - m * m, 0)).astype('float32')


def hitung_fitur(refl):
    """refl: array (6, baris, kolom) reflektansi 0-1 (B2,B3,B4,B8,B11,B12) -> (dict ciri, mask valid)."""
    refl = np.asarray(refl, 'float32')
    valid = np.isfinite(refl).all(0) & (refl[0] > 0)
    # kuantisasi 1e-4, sama dengan salinan kerja uint16 di notebook
    refl = np.clip(np.rint(np.nan_to_num(refl) * 10000), 0, 65535) / 10000
    b2, b3, b4, b8, b11, b12 = (refl[i].astype('float32') for i in range(6))
    f = dict(B2=b2, B3=b3, B4=b4, B8=b8, B11=b11, B12=b12)
    den = b11 - b12
    f['CVI_padat'] = np.clip(bagi(b8 - b11, den, 0.005), -10, 10)
    f['CVI_jarang'] = np.clip(bagi(b8 - b4, den, 0.005), -10, 10)
    f['NDVI'] = bagi(b8 - b4, b8 + b4)
    f['MNDWI'] = bagi(b3 - b11, b3 + b11)
    f['NDMI'] = bagi(b8 - b11, b8 + b11)
    f['NBR'] = bagi(b8 - b12, b8 + b12)
    f['EVI'] = np.clip(bagi(2.5 * (b8 - b4), b8 + 6 * b4 - 7.5 * b2 + 1), -1, 2)
    f['NDVI_rata5'], f['NDVI_std5'] = statistik_lokal(f['NDVI'], valid)
    _, f['B8_std5'] = statistik_lokal(b8, valid)
    return f, valid


def matriks(f, mask, kolom):
    X = np.stack([f[k][mask] for k in kolom], axis=1)
    return np.nan_to_num(X, nan=-10.0)


def keputusan(P, t):
    """Kelapa bila P(padat)+P(jarang) >= t, lalu pilih yang lebih besar."""
    return np.where(P[:, 1] + P[:, 2] >= t, np.where(P[:, 1] >= P[:, 2], 2, 3), 1)


def proba_3kelas(bundle, X):
    """Probabilitas (n, 3) urut kelas 1,2,3 (kelas yang tak ada di data latih = 0)."""
    P = np.zeros((len(X), 3), 'float32')
    P[:, np.array(bundle['kelas_model']) - 1] = bundle['model'].predict_proba(X)
    return P


def klasifikasi_citra(refl, bundle, batas_kandidat=True, progress=None, batch=20_000):
    """Pipeline 4 tahap pada satu citra (6, H, W). Mengembalikan (peta uint8, prob_kelapa float32).
    Kode: 0 = tanpa data, 1 = non-kelapa, 2 = kelapa padat, 3 = kelapa jarang."""
    ndvi_min, mmu = bundle['ndvi_min'], bundle['mmu_pixel']
    f, valid = hitung_fitur(refl)

    # Tahap 2: multi-ambang (NDVI, MNDWI). Elevasi tak tersedia pada aplikasi ini.
    with np.errstate(invalid='ignore'):
        kand = valid & (f['NDVI'] >= ndvi_min) & (f['MNDWI'] < 0)
    # Tahap 3: sieve pada mask kandidat
    awal = np.where(valid, np.where(kand, 2, 1), 0).astype('uint8')
    halus = sieve(awal, size=mmu, mask=(awal > 0).astype('uint8'), connectivity=8)
    halus[awal == 0] = 0
    kand = halus == 2

    # Tahap 4: klasifikasi hanya pada kandidat
    kelas = np.where(valid, 1, 0).astype('uint8')
    prob = np.zeros(valid.shape, 'float32')
    if kand.any():
        X = matriks(f, kand, bundle['kolom'])
        P = np.zeros((len(X), 3), 'float32')
        for i, a in enumerate(range(0, len(X), batch)):
            P[a:a + batch] = proba_3kelas(bundle, X[a:a + batch])
            if progress:
                progress(min((a + batch) / len(X), 1.0))
        kelas[kand] = keputusan(P, bundle['ambang'])
        prob[kand] = P[:, 1] + P[:, 2]

    # Penyempurnaan akhir: sieve pada peta hasil
    peta = sieve(kelas, size=mmu, mask=(kelas > 0).astype('uint8'), connectivity=8)
    peta[kelas == 0] = 0
    return peta, prob
