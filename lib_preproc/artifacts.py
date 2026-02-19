import numpy as np
import pywt
import scipy.stats
import mne
from .config import WaveletIQRParams

def wavelet_iqr_correct_1d(x: np.ndarray, p: WaveletIQRParams):
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 8:
        return x.copy(), 0.0

    w = pywt.Wavelet(p.wavelet)
    max_level = pywt.dwt_max_level(data_len=n, filter_len=w.dec_len)
    level = max_level if (p.level_cap is None or p.level_cap <= 0) else min(p.level_cap, max_level)

    coeffs = pywt.wavedec(x, p.wavelet, mode=p.mode, level=level)
    n_outliers = 0
    total_len = 0
    
    # Threshold detail coefficients (skip approximation at index 0)
    for i in range(1, len(coeffs)):
        d = coeffs[i]
        total_len += d.size
        med = np.median(d)
        iqr = scipy.stats.iqr(d)
        if iqr < 1e-15:
            continue
        
        thr_lo = med - p.iqr_k * iqr
        thr_hi = med + p.iqr_k * iqr
        
        outlier_mask = (d < thr_lo) | (d > thr_hi)
        n_outliers += np.sum(outlier_mask)
        d[outlier_mask] = med
        coeffs[i] = d

    x_corr = pywt.waverec(coeffs, p.wavelet, mode=p.mode)
    if x_corr.size > n:
        x_corr = x_corr[:n]
    
    outlier_frac = n_outliers / total_len if total_len > 0 else 0.0
    return x_corr, outlier_frac

def apply_wavelet_to_raw(raw: mne.io.BaseRaw, p: WaveletIQRParams):
    """
    Applies Wavelet-IQR correction to each channel in redundant MNE raw object.
    """
    import mne
    raw_corr = raw.copy()
    data = raw_corr.get_data()
    outlier_stats = {}
    
    for i, ch in enumerate(raw_corr.ch_names):
        x_corr, frac = wavelet_iqr_correct_1d(data[i], p)
        data[i] = x_corr
        outlier_stats[ch] = frac
        
    raw_corr._data = data
    return raw_corr, outlier_stats
