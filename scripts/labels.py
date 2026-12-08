"""Single source of truth for which label JSON belongs to which video's frames.

The shipped dataset has misfiled ground truth (CAMMA-public/cholectrack20#10):
  - Validation/VID30/VID30.json holds VID17's boxes and track ids, so it is wrong for VID30's frames.
  - Training/VID31/VID31.json holds VID30's labels (2717 keys == VID30's 2717 PNGs).
    The user verified this visually on all frames on 2026-10-01 (work/data_prep/verification/remap_check/).
  - VID31's own labels are not shipped at all.
The dataset stays read-only; the remap only happens here.
"""
import json
from pathlib import Path

from paths import DATA as DATA_ROOT

# video whose frames we use -> label file that actually describes them
LABEL_OVERRIDES = {"VID30": DATA_ROOT / "Training" / "VID31" / "VID31.json"}
# videos with no correct labels: frames exist, ground truth does not
EXCLUDED = {"VID31"}


def label_path(vid_dir: Path) -> Path:
    return LABEL_OVERRIDES.get(vid_dir.name, vid_dir / f"{vid_dir.name}.json")


def load_labels(vid_dir: Path) -> dict:
    with open(label_path(vid_dir)) as f:
        return json.load(f)


def videos(split_dir: Path):
    """Video folders of a split that have trustworthy labels, sorted."""
    return sorted(p for p in split_dir.iterdir()
                  if p.is_dir() and p.name.startswith("VID") and p.name not in EXCLUDED)
