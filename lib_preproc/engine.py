import os
import gc
import logging
import warnings
import json
import datetime
import numpy as np
import pandas as pd
import mne
import scipy.stats
from typing import List, Dict, Any, Optional, Tuple

from .utils import (
    robust_scale_mad, setup_logging, _hz_tag, _clip01, 
    natural_sort_key, base_channel_name, channel_wavelength_or_chrom,
    plot_hist, plot_example_pre_post, plot_motion_candidates_summary
)
from .config import MorphParams, RangeParams, WaveletIQRParams, QCThresholds
from .qc import (
    compute_morph_metrics, compute_range_metrics, compute_cardiac_metrics, 
    compute_sci, compute_epoch_qc
)
from .artifacts import apply_wavelet_to_raw
from .io_handler import save_metadata, get_env_info

def _weight_from_sci(sci: np.ndarray, sci_lo: float = 0.30, sci_hi: float = 0.70) -> np.ndarray:
    return _clip01((np.asarray(sci) - sci_lo) / max(1e-12, (sci_hi - sci_lo)))

def parse_trials_from_annotations(raw, trigger_regex, epoch_duration):
    import re
    ann = raw.annotations
    rows = []
    patt = re.compile(trigger_regex, re.IGNORECASE)
    for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
        m = patt.match(str(desc))
        if not m: continue
        rows.append({
            "condition": m.group(1).capitalize(),
            "trial_index": int(m.group(2)),
            "onset": float(onset),
            "duration": float(dur) if (dur and float(dur) > 0) else float(epoch_duration),
        })
    return pd.DataFrame(rows).sort_values(["condition", "trial_index"]).reset_index(drop=True) if rows else pd.DataFrame()

def process_subject(
    snirf_path: str,
    output_dir: str,
    roi_map: Dict[str, str],
    resample_intensity_hz: float,
    final_resample_hz: float,
    final_bandpasses: List[Tuple[float, float]],
    wavelet_iqr_ks: List[float],
    wavelet_level_cap: int,
    epoch_duration: float,
    trigger_regex: str,
    conditions: List[str],
    ppf: Tuple[float, float],
    qc: QCThresholds,
    anti_alias_cutoff_hz: Optional[float] = None,
    min_channels_per_roi: int = 1,
    min_roi_retention_rate: float = 0.0,
):
    subject_id = os.path.basename(os.path.dirname(snirf_path)) if os.path.basename(snirf_path).endswith('.snirf') else os.path.basename(snirf_path).replace('.snirf', '')
    subj_out_dir = os.path.join(output_dir, subject_id)
    os.makedirs(subj_out_dir, exist_ok=True)
    
    log = setup_logging(os.path.join(subj_out_dir, f"{subject_id}_processing.log"))
    log.info(f"--- Processing: {subject_id} ---")

    raw = None
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            raw = mne.io.read_raw_snirf(snirf_path, preload=True, verbose=False)
        
        if resample_intensity_hz > 0:
            raw.resample(resample_intensity_hz, npad="auto", verbose=False)
        
        # 1. Intensity QC
        data_i = raw.get_data()
        sfreq = raw.info["sfreq"]
        mismatch = float(np.mean((np.median(data_i, axis=1) > 0) & (np.median(data_i, axis=1) < 3))) < 0.5
        
        ch_qc = []
        for i, ch in enumerate(raw.ch_names):
            m = {**compute_range_metrics(data_i[i]), **compute_morph_metrics(data_i[i], sfreq)}
            m.update({"ch_name": ch, "subject_id": subject_id, "base_channel": base_channel_name(ch), "roi": roi_map.get(base_channel_name(ch), "")})
            m["qc_grade_intensity"] = "C_bad" if (m["near_zero_frac"] > qc.hard_near_zero_frac or m["flatline_frac"] > qc.hard_flatline_frac) else "A_good"
            ch_qc.append(m)
        df_ch = pd.DataFrame(ch_qc)

        # 2. Trials & Epoch QC
        df_trials = parse_trials_from_annotations(raw, trigger_regex, epoch_duration)
        df_epoch = compute_epoch_qc(raw, df_trials, subject_id, qc, MorphParams(), RangeParams(), mismatch) if not df_trials.empty else pd.DataFrame()

        # 3. OD & SCI/Cardiac (Pre-motion)
        raw_od = mne.preprocessing.nirs.optical_density(raw, verbose=False)
        df_ch["sci"] = compute_sci(raw_od)
        df_card_pre = compute_cardiac_metrics(raw_od)
        df_ch = df_ch.merge(df_card_pre, on="ch_name", how="left")

        # 4. Motion Correction Selection
        chosen_k, raw_od_final, motion_stats = select_best_motion(raw_od, wavelet_iqr_ks, wavelet_level_cap, qc, df_ch, subj_out_dir, subject_id, log)
        
        # 5. Hb Conversion
        raw_hb = mne.preprocessing.nirs.beer_lambert_law(raw_od_final, ppf=ppf)
        
        # 6. Final Signal Processing (Anti-alias, Resample, Bandpass)
        hb_outputs = []
        raw_hb_res = raw_hb.copy()
        if final_resample_hz > 0:
            cutoff = anti_alias_cutoff_hz if anti_alias_cutoff_hz else min(max([bp[1] for bp in final_bandpasses] + [0.15]), final_resample_hz * 0.4)
            raw_hb_res.filter(None, cutoff, verbose=False).resample(final_resample_hz, verbose=False)
        
        for (l, h) in final_bandpasses:
            with warnings.catch_warnings():
                # Suppress the specific filter_length warning for low-frequency FIR filters
                warnings.filterwarnings("ignore", message="filter_length .* is longer than the signal")
                f = raw_hb_res.copy().filter(l, h, verbose=False)
            tag = f"bp{str(l).replace('.','p')}_{str(h).replace('.','p')}_{_hz_tag(raw_hb_res.info['sfreq'])}"
            path = os.path.join(subj_out_dir, f"{subject_id}_hb_{tag}_raw.fif")
            f.save(path, overwrite=True, verbose=False)
            hb_outputs.append({"bandpass": (l, h), "tag": tag, "path": path})

        # 7. Statistics & Weights
        df_weights, df_block, df_roi = calculate_summary_stats(df_ch, df_epoch, conditions, qc, min_channels_per_roi, min_roi_retention_rate, subject_id)

        # 8. Export All
        df_ch.to_csv(os.path.join(subj_out_dir, f"{subject_id}_channel_wl_qc.csv"), index=False)
        if not df_epoch.empty: df_epoch.to_csv(os.path.join(subj_out_dir, f"{subject_id}_epoch_channel_wl_qc.csv"), index=False)
        df_block.to_csv(os.path.join(subj_out_dir, f"{subject_id}_block_qc.csv"), index=False)
        df_roi.to_csv(os.path.join(subj_out_dir, f"{subject_id}_roi_qc.csv"), index=False)
        df_weights.to_csv(os.path.join(subj_out_dir, f"{subject_id}_channel_condition_weights.csv"), index=False)
        
        plot_hist(df_ch["sci"].dropna(), "SCI Distribution", os.path.join(subj_out_dir, f"{subject_id}_sci_hist.png"), "SCI")
        
        meta = {
            "subject_id": subject_id, "wavelet_k": chosen_k, "hb_outputs": hb_outputs,
            "env": get_env_info(), "params": {"final_resample_hz": final_resample_hz, "wavelet_ks": wavelet_iqr_ks}
        }
        save_metadata(os.path.join(subj_out_dir, f"{subject_id}_qc_metadata.json"), meta)

        log.info(f"[Done] {subject_id}")
        return {"subject_id": subject_id, "status": "Success"}
    except Exception as e:
        log.exception(f"Error: {e}")
        return {"subject_id": subject_id, "status": "Error", "error": str(e)}
    finally:
        if raw: del raw
        gc.collect()

def select_best_motion(raw_od, ks, level_cap, qc, df_ch, out_dir, sid, log):
    sfreq = raw_od.info["sfreq"]
    data_pre = raw_od.get_data()
    spike_pre = np.array([compute_morph_metrics(data_pre[i], sfreq)["spike_frac"] for i in range(len(raw_od.ch_names))])
    ratio_pre = df_ch.set_index("ch_name")["cardiac_to_hf_ratio"].reindex(raw_od.ch_names).values
    
    ok_mask = (df_ch.set_index("ch_name")["qc_grade_intensity"].reindex(raw_od.ch_names) != "C_bad").values
    candidates = []
    
    for k in ks:
        raw_corr, _ = apply_wavelet_to_raw(raw_od, WaveletIQRParams(iqr_k=k, level_cap=level_cap))
        data_post = raw_corr.get_data()
        spike_post = np.array([compute_morph_metrics(data_post[i], sfreq)["spike_frac"] for i in range(len(raw_od.ch_names))])
        df_card_post = compute_cardiac_metrics(raw_corr)
        ratio_post = df_card_post.set_index("ch_name")["cardiac_to_hf_ratio"].reindex(raw_od.ch_names).values
        
        spike_drop = np.nanmedian((spike_pre - spike_post) / np.maximum(spike_pre, 1e-12))
        ratio_drop = np.nanmedian((ratio_pre - ratio_post) / np.maximum(np.abs(ratio_pre), 1e-12))
        
        bad = (ratio_drop > qc.cardiac_drop_max) or (spike_drop < qc.spike_drop_min)
        candidates.append({"k": k, "raw": raw_corr, "bad": bad, "spike_drop": spike_drop, "ratio_drop": ratio_drop})
        plot_example_pre_post(raw_od, raw_corr, 0, os.path.join(out_dir, f"{sid}_k{k}_example.png"), f"k={k}")

    best = sorted(candidates, key=lambda x: (x["bad"], x["ratio_drop"], -x["spike_drop"]))[0]
    plot_motion_candidates_summary(pd.DataFrame(candidates).rename(columns={"k": "param", "spike_drop":"med_spike_drop", "ratio_drop":"med_ratio_drop"}).assign(method="wavelet"), os.path.join(out_dir, f"{sid}_motion_summary.png"))
    return best["k"], best["raw"], best

def calculate_summary_stats(df_ch, df_epoch, conditions, qc, min_ch_roi, min_roi_rate, sid):
    if df_epoch.empty: return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    
    d = df_epoch.copy()
    d["kept"] = ~d["epoch_bad"]
    base_counts = d.groupby(["condition", "base_channel"]).agg(n_total=("kept", "count"), n_kept=("kept", "sum")).reset_index()
    base_counts["epoch_kept_rate"] = base_counts["n_kept"] / base_counts["n_total"]
    
    df_base = df_ch.groupby("base_channel").agg({
        "roi": "first", "sci": "mean", "qc_grade_intensity": lambda x: "C_bad" if any(x=="C_bad") else "A_good",
        "cardiac_hr_bpm": "mean", "cardiac_snr_db": "mean"
    }).reset_index()
    
    df_w = base_counts.merge(df_base, on="base_channel", how="left")
    df_w["w_sci"] = _weight_from_sci(df_w["sci"].values)
    df_w["weight"] = df_w["epoch_kept_rate"] * df_w["w_sci"]
    mask_fail = (df_w["qc_grade_intensity"] == "C_bad") | (df_w["n_kept"] < qc.min_epochs_per_condition)
    df_w.loc[mask_fail, "weight"] = 0.0
    df_w["subject_id"] = sid
    
    # ROI & Block summaries
    block = df_w.groupby("condition").agg(block_epoch_kept_rate_median=("epoch_kept_rate", "median")).reset_index()
    block["subject_id"] = sid
    
    roi = df_w.groupby(["condition", "roi"]).agg(n_ch_total=("base_channel", "count"), n_ch_kept=("weight", lambda x: sum(x > 0))).reset_index()
    roi["roi_has_min_channels"] = (roi["n_ch_kept"] >= min_ch_roi) & (roi["n_ch_kept"]/roi["n_ch_total"] >= min_roi_rate)
    roi["subject_id"] = sid
    
    return df_w, block, roi
