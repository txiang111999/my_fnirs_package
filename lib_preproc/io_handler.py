import os
import json
import pandas as pd
import datetime
import sys
from typing import Dict, Optional

def load_roi_map(roi_map_path: Optional[str]) -> Dict[str, str]:
    if not roi_map_path or not os.path.exists(roi_map_path):
        return {}
    df = pd.read_csv(roi_map_path)
    base_keys = ["base_channel", "channel", "ch_base", "nc", "源", "source", "pair"]
    roi_keys = ["roi", "region", "脑区", "roi_label", "region_label"]

    roi_col = next((c for c in df.columns if any(k in c.lower() for k in roi_keys)), None)
    key_col = next((c for c in df.columns if any(k in c.lower() for k in base_keys)), None)

    if key_col is None or roi_col is None:
        if df.shape[1] >= 2: key_col, roi_col = df.columns[0], df.columns[1]
        else: return {}

    mapping: Dict[str, str] = {}
    for _, row in df[[key_col, roi_col]].iterrows():
        k, v = str(row[key_col]).strip(), str(row[roi_col]).strip()
        if k and v: mapping[k] = v
    return mapping

def save_metadata(output_path: str, metadata: dict):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

def get_env_info():
    import mne
    import pandas
    import numpy
    import joblib
    try:
        import platform
        os_info = f"{platform.system()} {platform.release()}"
    except:
        os_info = "Unknown"
    return {
        "mne_version": mne.__version__,
        "pandas_version": pandas.__version__,
        "numpy_version": numpy.__version__,
        "joblib_version": joblib.__version__,
        "python_version": sys.version,
        "timestamp": datetime.datetime.now().isoformat(),
        "os": os_info
    }
