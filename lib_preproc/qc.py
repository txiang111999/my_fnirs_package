import numpy as np
import pandas as pd
import scipy.signal
import scipy.stats
import mne
import re
from typing import Tuple, Optional
from .utils import (
    robust_scale_mad, contiguous_true_runs, safe_quantile, 
    base_channel_name, channel_wavelength_or_chrom
)
from .config import MorphParams, RangeParams, QCThresholds

def compute_morph_metrics(x: np.ndarray, sfreq: float, p: Optional[MorphParams] = None):
    if p is None: p = MorphParams()
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return {"near_zero_frac": np.nan, "flatline_frac": np.nan, "spike_frac": np.nan}

    med = np.median(x)
    thr_near = max(1e-12, p.near_zero_rel_alpha * (med if np.isfinite(med) else 0.0))
    near_zero_frac = float(np.mean(x < thr_near))

    d = np.diff(x)
    s = robust_scale_mad(d)
    flat_pt = np.abs(d) < p.flatline_beta * s
    min_len = max(1, int(round(p.min_flatline_run_sec * sfreq)))
    runs = contiguous_true_runs(flat_pt)
    flat_mask = np.zeros_like(flat_pt, dtype=bool)
    for a, b in runs:
        if (b - a) >= min_len: flat_mask[a:b] = True
    flatline_frac = float(np.mean(flat_mask))
    spike_frac = float(np.mean(np.abs(d) > p.spike_gamma * s))

    return {"near_zero_frac": near_zero_frac, "flatline_frac": flatline_frac, "spike_frac": spike_frac}

def compute_range_metrics(x: np.ndarray, rp: Optional[RangeParams] = None):
    if rp is None: rp = RangeParams()
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return {"out_of_range_frac": np.nan, "in_good_range_frac": np.nan, "median_I": np.nan, "p01_I": np.nan, "p99_I": np.nan}
    out = (x < rp.acceptable_min) | (x > rp.acceptable_max)
    good = (x >= rp.good_min) & (x <= rp.good_max)
    return {
        "out_of_range_frac": float(np.mean(out)),
        "in_good_range_frac": float(np.mean(good)),
        "median_I": float(np.median(x)),
        "p01_I": safe_quantile(x, 0.01),
        "p99_I": safe_quantile(x, 0.99),
    }

def bandpower_welch(x: np.ndarray, fs: float, fmin: float, fmax: float, win_sec: float = 4.0) -> float:
    if x.size < int(fs * 2): return float("nan")
    nperseg = max(8, int(round(fs * win_sec)))
    freqs, psd = scipy.signal.welch(x, fs=fs, nperseg=nperseg)
    m = (freqs >= fmin) & (freqs <= fmax)
    return float(np.mean(psd[m])) if np.any(m) else float("nan")

def compute_cardiac_metrics(raw_od: mne.io.BaseRaw, cardiac_band_hz=(0.5, 2.0), hr_search_band_hz=(0.8, 2.0), hf_noise_band_hz=(2.0, 4.0)) -> pd.DataFrame:
    sfreq = float(raw_od.info["sfreq"])
    data = raw_od.get_data()
    def _safe_band(b, sf):
        nyq = 0.5 * sf
        lo = float(max(0.0, b[0]))
        hi = float(min(b[1], max(lo + 1e-6, nyq - 1e-6)))
        return (lo, hi)
    hr_eff = _safe_band(hr_search_band_hz, sfreq)
    hf_eff = _safe_band(hf_noise_band_hz, sfreq)
    rows = []
    for ci, ch in enumerate(raw_od.ch_names):
        x = data[ci]
        p_c = bandpower_welch(x, sfreq, cardiac_band_hz[0], cardiac_band_hz[1])
        p_hf = bandpower_welch(x, sfreq, hf_eff[0], hf_eff[1])
        peak_freq = hr_bpm = snr_db = float("nan")
        try:
            nperseg = int(min(len(x), max(16, round(8.0 * sfreq))))
            f, Pxx = scipy.signal.welch(x, fs=sfreq, nperseg=nperseg, window="hann", noverlap=int(0.5*nperseg), detrend="constant")
            m_hr = (f >= hr_eff[0]) & (f <= hr_eff[1])
            if np.any(m_hr):
                idx = np.nanargmax(Pxx[m_hr])
                peak_freq = float(f[m_hr][idx])
                hr_bpm = 60.0 * peak_freq
                m_hf_full = (f >= hf_eff[0]) & (f <= hf_eff[1])
                if np.any(m_hf_full):
                    hf_floor = np.nanmedian(Pxx[m_hf_full])
                    if hf_floor > 0: snr_db = 10.0 * np.log10(Pxx[m_hr][idx] / hf_floor)
        except: pass
        rows.append({"ch_name": ch, "cardiac_peak_power": p_c, "cardiac_peak_freq_hz": peak_freq, "cardiac_hr_bpm": hr_bpm, "cardiac_snr_db": snr_db, "cardiac_hf_noise_power": p_hf, "cardiac_to_hf_ratio": p_c/p_hf if p_hf>0 else np.nan})
    return pd.DataFrame(rows)

def compute_sci(raw_od: mne.io.BaseRaw, l_freq: float = 0.5, h_freq: float = 2.5) -> np.ndarray:
    import re
    raw_filt = raw_od.copy().filter(l_freq=l_freq, h_freq=h_freq, phase='zero', verbose=False)
    data = raw_filt.get_data()
    ch_names = raw_filt.ch_names
    base_names = [c.split()[0] for c in ch_names]
    unique_bases = sorted(list(set(base_names)), key=lambda x: (int(re.search(r'S(\d+)', x).group(1)), int(re.search(r'D(\d+)', x).group(1))) if re.search(r'S(\d+)_D(\d+)', x) else x)
    sci_dict = {}
    for base in unique_bases:
        indices = [i for i, b in enumerate(base_names) if b == base]
        if len(indices) == 2:
            d1, d2 = data[indices[0]], data[indices[1]]
            if np.std(d1) > 1e-12 and np.std(d2) > 1e-12:
                r, _ = scipy.stats.pearsonr(d1, d2)
                sci_dict[base] = float(r)
            else: sci_dict[base] = 0.0
        else: sci_dict[base] = 0.0
    return np.array([sci_dict.get(b, 0.0) for b in base_names])

def compute_epoch_qc(raw_intensity, trials_df, subject_id, qc: QCThresholds, morph_params, range_params, mismatch):
    epoch_rows = []
    sfreq = raw_intensity.info["sfreq"]
    max_t = raw_intensity.times[-1]
    
    for _, trial in trials_df.iterrows():
        cond, idx, t0, dur = trial["condition"], trial["trial_index"], trial["onset"], trial["duration"]
        t1 = t0 + dur
        if t0 >= max_t: continue
        t1 = min(t1, max_t)
        if t1 <= t0 + 1.0/sfreq: continue
        
        seg = raw_intensity.copy().crop(tmin=t0, tmax=t1, verbose=False)
        data_seg = seg.get_data()
        
        for ci, ch in enumerate(seg.ch_names):
            x = data_seg[ci]
            morph_e = compute_morph_metrics(x, sfreq, morph_params)
            rng_e = compute_range_metrics(x, range_params)
            
            bad_flags = []
            if (not mismatch) and (rng_e["out_of_range_frac"] > qc.epoch_out_of_range_thresh): bad_flags.append("epoch_out_of_range")
            if morph_e["spike_frac"] > qc.epoch_spike_frac_thresh: bad_flags.append("epoch_spike")
            if morph_e["near_zero_frac"] > qc.epoch_near_zero_frac_thresh: bad_flags.append("epoch_near_zero")
            if morph_e["flatline_frac"] > qc.epoch_flatline_frac_thresh: bad_flags.append("epoch_flatline")
            
            epoch_rows.append({
                "subject_id": subject_id, "condition": cond, "trial_index": idx, "epoch_onset": t0, "epoch_offset": t1,
                "ch_name": ch, "base_channel": base_channel_name(ch), "wl_or_chrom": channel_wavelength_or_chrom(ch),
                "epoch_bad": len(bad_flags) > 0, "epoch_bad_reason": "|".join(bad_flags),
                "epoch_out_of_range_frac": rng_e["out_of_range_frac"], "epoch_spike_frac": morph_e["spike_frac"],
                "epoch_near_zero_frac": morph_e["near_zero_frac"], "epoch_flatline_frac": morph_e["flatline_frac"]
            })
    return pd.DataFrame(epoch_rows)
