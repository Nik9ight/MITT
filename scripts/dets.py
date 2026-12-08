"""Load cached test-split detections (from cache_dets.py), optionally dropping 'Out of Body' frames.

OOB frames are the dataset's fixed anonymization screen, found frame-exactly by find_oob.py
(template match, no ground truth involved). The detector never saw that screen in training, and it
hallucinates ~70 boxes/frame on it (~3/frame at conf >= 0.3). The raw cache is never modified;
filtering happens here, at load time.
"""
import json
from pathlib import Path

import numpy as np

import paths


def oob_mask(vid):
    o = json.load(open(paths.OOB / f"{vid}.json"))
    m = np.zeros(o["n_frames"], bool)
    for a, b in o["segments"]:
        m[a:b + 1] = True
    return m


def load_dets(cache, vid, drop_oob=True, min_conf=0.0):
    """cache: a detection-cache folder (e.g. paths.CACHE_TEST_DETS) or its name under experiments/cache/.
    Returns dict of arrays frame / xyxy / conf / cls, plus n_frames and the oob mask."""
    cache = Path(cache) if "/" in str(cache) else paths.CACHE / cache
    z = np.load(cache / f"{vid}.npz")
    d = {k: z[k] for k in ("frame", "xyxy", "conf", "cls")}
    m = oob_mask(vid)
    keep = d["conf"] >= min_conf
    if drop_oob:
        keep &= ~m[d["frame"]]
    d = {k: v[keep] for k, v in d.items()}
    d["n_frames"], d["oob"] = len(m), m
    return d
