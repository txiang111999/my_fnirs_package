from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import os
import json
import sys

# Try to import yaml, fallback to None
try:
    import yaml
except ImportError:
    yaml = None

@dataclass
class MorphParams:
    near_zero_rel_alpha: float = 0.02
    flatline_beta: float = 0.10
    spike_gamma: float = 8.0
    min_flatline_run_sec: float = 2.0

@dataclass
class RangeParams:
    acceptable_min: float = 0.003
    acceptable_max: float = 2.5
    good_min: float = 0.8
    good_max: float = 1.2

@dataclass
class WaveletIQRParams:
    wavelet: str = "db4"
    mode: str = "symmetric"
    level_cap: int = 9
    iqr_k: float = 1.5

@dataclass
class QCThresholds:
    epoch_out_of_range_thresh: float = 0.30
    epoch_spike_frac_thresh: float = 0.05
    epoch_near_zero_frac_thresh: float = 0.05
    epoch_flatline_frac_thresh: float = 0.05
    hard_near_zero_frac: float = 0.20
    hard_flatline_frac: float = 0.20
    cardiac_peak_power_min: float = 0.0
    cardiac_snr_db_min: float = 0.0
    cardiac_drop_max: float = 0.30
    spike_drop_min: float = 0.10
    hr_min: float = 40.0
    hr_max: float = 150.0
    min_epochs_per_condition: int = 4

def load_config(config_path: str) -> dict:
    if not config_path:
        raise ValueError("config_path is empty.")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")

    if config_path.lower().endswith(('.yaml', '.yml')):
        if yaml is None:
            print(f"[Config] Error: 'pyyaml' is not installed for {config_path}")
            sys.exit(1)
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)
