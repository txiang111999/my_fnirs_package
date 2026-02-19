#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2: Modularized fNIRS Preprocessing (v14.0)
==============================================
Main Entry Point. Orchestrates batch processing using lib_preproc package.
"""

import argparse
import os
import glob
import logging
from joblib import Parallel, delayed

from lib_preproc.config import load_config, QCThresholds
from lib_preproc.utils import setup_logging
from lib_preproc.io_handler import load_roi_map
from lib_preproc.engine import process_subject

def main():
    parser = argparse.ArgumentParser(description="Modular fNIRS Preprocessing v14.0")
    parser.add_argument("--config", required=True, help="Path to config.yml")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Number of parallel jobs")
    args = parser.parse_args()

    # 1. Load Config
    cfg = load_config(args.config)
    
    # 2. Setup Logging
    log = setup_logging()
    log.info("=== fNIRS Modular Preprocessing v14.0 ===")

    # 3. Prepare Paths
    data_dir = cfg.get("data_dir")
    output_dir = cfg.get("output_dir")
    roi_map = load_roi_map(cfg.get("roi_map_path"))
    
    snirf_files = glob.glob(os.path.join(data_dir, "**", "*.snirf"), recursive=True)
    log.info(f"Found {len(snirf_files)} .snirf files.")

    # 4. Map settings to engine parameters
    qc_params = QCThresholds(**cfg.get("qc", {}))
    
    # 5. Parallel Processing
    Parallel(n_jobs=args.n_jobs)(
        delayed(process_subject)(
            snirf_path=f,
            output_dir=output_dir,
            roi_map=roi_map,
            resample_intensity_hz=cfg.get("intensity_resample_hz", 0.0),
            final_resample_hz=cfg.get("final_resample_hz", 0.0),
            final_bandpasses=cfg.get("bandpasses", [[0.005, 0.1]]),
            wavelet_iqr_ks=cfg.get("wavelet_iqr_ks", [1.5]),
            wavelet_level_cap=cfg.get("wavelet_level_cap", 9),
            epoch_duration=cfg.get("epoch_duration", 10.0),
            trigger_regex=cfg.get("trigger_regex", r"^([a-zA-Z0-9]+)_(\d+)$"),
            conditions=cfg.get("conditions", []),
            ppf=(cfg.get("ppf_hbo", 6.5), cfg.get("ppf_hbr", 5.9)),
            qc=qc_params,
            anti_alias_cutoff_hz=cfg.get("anti_alias_cutoff_hz"),
            min_channels_per_roi=cfg.get("min_channels_per_roi", 1),
            min_roi_retention_rate=cfg.get("min_roi_retention_rate", 0.0)
        )
        for f in snirf_files
    )

    log.info("Batch processing complete.")

if __name__ == "__main__":
    main()
