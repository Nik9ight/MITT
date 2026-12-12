"""Single source of truth for every location in the project. Scripts import from here; nothing else hard-codes paths.

Layout (see work/README.md):
  external/      third-party code and pretrained weights (unmodified, except the numpy-2 patch in TrackEval)
  data_prep/     data derived from the read-only dataset (regenerable): MOT GT, YOLO datasets, OOB segments, GMC warps,
                 verification artefacts and dataset snapshots
  experiments/   one folder per experiment, named <STAGE><NN>_<description>, registered in work/EXPERIMENTS.md
"""
import os
from pathlib import Path

DATA = Path(os.environ.get("SURGITRACK_DATA", "/home/imran/Desktop/Surgi_Track/data >")).expanduser().resolve()
WORK = Path(os.environ.get("SURGITRACK_WORK", Path(__file__).resolve().parents[1])).expanduser().resolve()
SCRIPTS = WORK / "scripts"

EXTERNAL = WORK / "external"
TRACKEVAL = EXTERNAL / "TrackEval"
CTK20_REPO = EXTERNAL / "cholectrack20_repo"
BYTETRACK = EXTERNAL / "ByteTrack"
BOTSORT = EXTERNAL / "BoT-SORT"
PRETRAINED = EXTERNAL / "pretrained"

PREP = WORK / "data_prep"
GT_MOT = PREP / "gt_mot"
OOB = PREP / "oob"
GMC = PREP / "gmc"
YOLO_DS = PREP / "yolo_datasets"
VERIFICATION = PREP / "verification"
SNAPSHOTS = VERIFICATION / "snapshots"

EXP = WORK / "experiments"
DET = EXP / "det"
DIR = EXP / "dir"
CACHE = EXP / "cache"
TRACK = EXP / "track"
ANALYSIS = EXP / "analysis"

# Fresh cloud reproduction IDs; DET14–16 / CACHE34–36 are reserved by Phase B.
VAST_RUN = dict(det="DET17_vast-trk22_s0", direction="DIR13_vast-trk22_s0",
                cache="CACHE37_val-vast-trk22_s0", track="TRK29_vast-trk22_s0")
# A changed detector batch is a separate experiment; never reuse the batch-16 outputs.
VAST_RUNS = {
    16: VAST_RUN,
    32: dict(det="DET18_vast-trk22_b32_s0", direction="DIR14_vast-trk22_b32_s0",
             cache="CACHE38_val-vast-trk22_b32_s0", track="TRK30_vast-trk22_b32_s0"),
}
# Resolution/batch pairs are registered experiments, not arbitrary output overrides.
VAST_TRAIN_RUNS = {(640, batch): names for batch, names in VAST_RUNS.items()}
VAST_TRAIN_RUNS[(832, 16)] = dict(
    det="DET20_vast-trk22_832_b16_fresh_s0", direction="DIR15_vast-trk22_832_b16_fresh_s0",
    cache="CACHE42_val-vast-trk22_832_b16_fresh_s0", track="TRK32_vast-trk22_832_b16_fresh_s0")
# DET19 / CACHE41 / TRK31 remain reserved for the superseded DIR14-reuse plan; never reuse those IDs.
# Matched detector-resolution experiments share the completed DIR14 checkpoint.
VAST_REUSED_DIRECTION = VAST_RUNS[32]["direction"]
VAST_DIRECTION_S3_PREFIX = "s3://imran-cse499b/results/TRK30_vast-trk22_b32_s0/"
VAST_REUSE_RUNS = {
    (640, 16): dict(det="DET21_vast-640_b16_dir14_s0", direction=VAST_REUSED_DIRECTION,
                    cache="CACHE43_val-vast-640_b16_dir14_s0", track="TRK33_vast-640_b16_dir14_s0"),
    (832, 16): dict(det="DET22_vast-832_b16_dir14_s0", direction=VAST_REUSED_DIRECTION,
                    cache="CACHE44_val-vast-832_b16_dir14_s0", track="TRK34_vast-832_b16_dir14_s0"),
}
# User-requested final test of the batch-32 cloud run (2026-12-09).
VAST_TEST_CACHES = {
    32: dict(test_dets="CACHE39_test-dets_DET18-nms03",
             test_dirfeat="CACHE40_test-dirfeat_DET18-nms03-DIR14"),
}
# Final tests are registered only when requested; select by tracking experiment to avoid ambiguity.
VAST_FINAL_TEST_RUNS = {
    VAST_RUNS[32]["track"]: dict(names=VAST_RUNS[32], detector_batch=32, detector_imgsz=640,
                                caches=VAST_TEST_CACHES[32]),
    VAST_REUSE_RUNS[(832, 16)]["track"]: dict(
        names=VAST_REUSE_RUNS[(832, 16)], detector_batch=16, detector_imgsz=832, reuse_direction=True,
        caches=dict(test_dets="CACHE45_test-dets_DET22-832-nms03",
                    test_dirfeat="CACHE46_test-dirfeat_DET22-832-nms03-DIR14")),
}
VAST_ENV = WORK / ".venv311"
VAST_SETUP = WORK / ".vast"

# --- the current pipeline (change here, not in scripts). Selected on VAL ONLY by the scripted no-leakage re-selection
#     TRK13 (RESEARCH_LOG step 14, 2026-10-26). Previous pipeline (test-informed): DET04 + DIR01 + CACHE01/02/03.
DET_RUN = DET / "DET07_yolo11l-640_remap"                    # val tracking HOTA 63.98 (with DIR01); best of DET04-07
DIR_RUN = DIR / "DIR02_fsl_pad050_letterbox_wcbal"           # val tracking HOTA 64.72 on DET07; best of DIR01-04
DET_NMS_IOU = 0.3                                            # detector NMS IoU: paper §4.2 value, adopted step 24 (TRK21 val +0.15);
                                                             # before: 0.7 (Ultralytics default; CACHE09/12/13)
# 25 fps test caches at NMS 0.3: IDs reserved, built ONLY when the user asks for the final evaluation (step 24). Until then a
# test run on these defaults fails (missing files), so the NMS 0.7 caches CACHE12/13 cannot be mixed with NMS 0.3 val.
CACHE_TEST_DETS = CACHE / "CACHE19_test-dets_DET07-nms03"
CACHE_TEST_DIRFEAT = CACHE / "CACHE20_test-dirfeat_DET07-nms03-DIR02"
CACHE_VAL = CACHE / "CACHE18_val-dets-dirfeat_DET07-nms03-DIR02"   # 1 fps val detections + features (NMS 0.3; before: CACHE09)
PIPELINE = TRACK / "TRK22_lost-sec_valsel"                  # current val-selected pipeline: selection.json pipeline_params
                                                            # (step 24; not yet scored on test)
HEADLINE = TRACK / "TRK22_lost-sec_valsel"                  # headline result (step 26): selection.json["test"] = 60.2 / 54.7 / 60.3;
                                                            # before: TRK16 (TRK13 config + stitching S1 + S2
                                                            # (step 16, TRK15) + S4 operator relabel (step 17)); before: TRK15, TRK13
GRID_ROOT = TRACK / "TRK07_hbgm-grid-protocols-A-D"          # default root for analyze_grid / analyze_errors (historical)


def track_exp(name):
    """Folder of a tracking experiment; it is also its TrackEval trackers root."""
    return TRACK / name
