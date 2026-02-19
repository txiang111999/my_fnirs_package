import os
import re
import sys
import logging
import numpy as np
import scipy.stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from typing import Tuple, Any, Optional

def _mad(x: np.ndarray) -> float:
    x = np.asarray(x)
    med = np.median(x)
    return float(np.median(np.abs(x - med)))

def robust_scale_mad(x: np.ndarray, eps: float = 1e-12) -> float:
    return 1.4826 * _mad(x) + eps

def safe_quantile(x: np.ndarray, q: float) -> float:
    x = np.asarray(x)
    if x.size == 0:
        return float("nan")
    return float(np.quantile(x, q))

def contiguous_true_runs(mask: np.ndarray):
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    diff = np.diff(mask.astype(int))
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1
    if mask[0]:
        starts = np.r_[0, starts]
    if mask[-1]:
        ends = np.r_[ends, mask.size]
    return list(zip(starts.tolist(), ends.tolist()))

def natural_sort_key(s: Any) -> Tuple[Any, ...]:
    s = str(s)
    return tuple(int(text) if text.isdigit() else text.lower()
                 for text in re.split('([0-9]+)', s))

def setup_logging(log_path: str = None, level=logging.INFO):
    logger = logging.getLogger("fNIRS_QC")
    logger.setLevel(level)
    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        handler_stream = logging.StreamHandler(sys.stdout)
        handler_stream.setFormatter(formatter)
        logger.addHandler(handler_stream)
        if log_path:
            handler_file = logging.FileHandler(log_path, mode="w", encoding="utf-8")
            handler_file.setFormatter(formatter)
            logger.addHandler(handler_file)
    return logger

def _hz_tag(x: float) -> str:
    val = float(x)
    if val <= 0:
        return "nativehz"
    s = f"{val:g}"
    return s.replace(".", "p") + "hz"

def _clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)

def base_channel_name(ch_name: str) -> str:
    if not isinstance(ch_name, str): return str(ch_name)
    return ch_name.split()[0]

def channel_wavelength_or_chrom(ch_name: str) -> str:
    parts = ch_name.split()
    return parts[1].lower() if len(parts) >= 2 else ""

def _savefig(path: str):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def plot_hist(values: np.ndarray, title: str, out_png: str, xlabel: str = ""):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    plt.figure(figsize=(6, 4))
    plt.hist(v, bins=30, color="#4C72B0", alpha=0.85)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    _savefig(out_png)

def plot_example_pre_post(raw_pre, raw_post, ch_idx, out_png, title):
    t = raw_pre.times
    x0 = raw_pre.get_data(picks=[ch_idx])[0]
    x1 = raw_post.get_data(picks=[ch_idx])[0]
    plt.figure(figsize=(10, 4))
    plt.plot(t, x0, label="pre", lw=1)
    plt.plot(t, x1, label="post", lw=1)
    plt.title(title + f" | {raw_pre.ch_names[ch_idx]}")
    plt.xlabel("Time (s)")
    plt.ylabel("Signal")
    plt.legend()
    _savefig(out_png)

def plot_motion_candidates_summary(df, out_png):
    if df.empty: return
    labels = [f"{r['method']}\n(k={r['param']})" for _, r in df.iterrows()]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.bar(x - width/2, df["med_spike_drop"].fillna(0), width, label='Med Spike Drop', color='#5DADE2')
    ax1.bar(x + width/2, df["med_ratio_drop"].fillna(0), width, label='Med Ratio Drop', color='#E74C3C')
    ax1.set_ylabel('Change Fraction')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.legend()
    ax1.set_title('Motion Correction Summary')
    _savefig(out_png)
