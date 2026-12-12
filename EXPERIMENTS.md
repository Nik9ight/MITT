# Experiment registry

Cloud reproduction reserved 2026-12-02: `setup_vast.sh` / `scripts/vast_retrain.py`.
On 2026-12-05 the user reported completing cloud setup/data acquisition and launching the default batch-16 command.
Cloud progress/results have not been inspected from this checkout; the selected pipeline remains TRK22.
On 2026-12-09 the user reported training complete and requested final test evaluation of the batch-32 run.
Remote validation/test scores remain unverified here. `scripts/vast_test.py` records test results under
`TRK30_vast-trk22_b32_s0/final_test/`, using its training manifest and completed validation as the gate.
On 2026-12-11 the user selected **832 px, detector batch 16** on a new GPU and then requested fresh training
of both models, with no dependency on the batch-32 run. The active preset is DET20 / DIR15 / CACHE42 / TRK32.
The earlier DIR14-reuse plan (DET19 / CACHE41 / TRK31) was superseded before launch; its IDs remain reserved.
On 2026-12-12 the user chose to download and reuse DIR14 from S3 for studying input resolution.
`--reuse-dir14` selects new batch-16 presets at 640 and 832 px; the fresh-direction presets remain available.
Workflow update 2026-12-12: `setup_vast.sh --setup-only` can overlap with dataset downloading in the same
checkout; training still requires both to finish. Experiment IDs, recipes and results are unchanged.
The user supplied the completed TRK34 validation log: mean HOTA **61.9644**, dataset unchanged, and then
requested final test evaluation. CACHE45/CACHE46 are reserved for this test; no held-out score is known yet.

| ID | Inputs and fixed settings | Status |
|---|---|---|
| `DET17_vast-trk22_s0` | DET07 recipe, generic YOLO11l, corrected YD2-equivalent data, 640 px, batch 16, 60 epochs, patience 15, seed 0 | cloud command launched (user report); outcome unverified |
| `DIR13_vast-trk22_s0` | DIR02 recipe, ImageNet EfficientNet-B0, pad 0.5/letterbox, within-class weights capped 10, batch 32, LR 3e-4, 132 epochs, patience 20, seed 0 | reserved for cloud retraining |
| `CACHE37_val-vast-trk22_s0` | DET17 + DIR13 on validation, NMS IoU 0.3, confidence 0.01 | reserved |
| `TRK29_vast-trk22_s0` | CACHE37, frozen TRK22 `pipeline_params`, validation only; manifest and dataset snapshots | reserved; HOTA unmeasured |
| `DET18_vast-trk22_b32_s0` | DET07 recipe with detector batch **32**, generic YOLO11l, 640 px, 60 epochs, patience 15, seed 0; fresh start | reserved 2026-12-05 at user request |
| `DIR14_vast-trk22_b32_s0` | Fresh DIR02 recipe, unchanged direction batch 32, paired with DET18 | reserved |
| `CACHE38_val-vast-trk22_b32_s0` | DET18 + DIR14 on validation, NMS IoU 0.3, confidence 0.01 | reserved |
| `TRK30_vast-trk22_b32_s0` | CACHE38, frozen TRK22 settings, validation only | reserved; HOTA unmeasured |
| `CACHE39_test-dets_DET18-nms03` | DET18 on eight test videos, 25 fps, 640 px, NMS IoU 0.3, confidence 0.01 | reserved 2026-12-09 for user-requested final test |
| `CACHE40_test-dirfeat_DET18-nms03-DIR14` | DIR14 features for CACHE39 after fixed OOB filtering | reserved 2026-12-09 for user-requested final test |
| `DET19_vast-trk22_832_b16_s0` | Proposed YOLO11l at 832 px, batch 16, paired with reused DIR14 | reserved; superseded before launch |
| `CACHE41_val-vast-trk22_832_b16_s0` | Proposed DET19 at 832 px + reused DIR14 validation cache | reserved; superseded before launch |
| `TRK31_vast-trk22_832_b16_s0` | Proposed CACHE41 + frozen TRK22 parameters | reserved; superseded before launch |
| `DET20_vast-trk22_832_b16_fresh_s0` | Fresh generic YOLO11l, corrected YD2-equivalent data, **832 px, batch 16**, 60 epochs, patience 15, seed 0 | reserved 2026-12-11; unmeasured |
| `DIR15_vast-trk22_832_b16_fresh_s0` | Fresh ImageNet EfficientNet-B0, DIR02 recipe, batch 32, LR 3e-4, 132 epochs, patience 20, seed 0 | reserved; unmeasured |
| `CACHE42_val-vast-trk22_832_b16_fresh_s0` | DET20 at **832 px** + fresh DIR15, NMS IoU 0.3, confidence 0.01; validation only | reserved |
| `TRK32_vast-trk22_832_b16_fresh_s0` | CACHE42, frozen TRK22 parameters, source snapshots; independent fresh training | reserved; validation HOTA unmeasured |
| `DET21_vast-640_b16_dir14_s0` | Generic YOLO11l, corrected data, 640 px, batch 16, 60 epochs, patience 15, seed 0; fixed DIR14 | reserved 2026-12-12 for matched resolution baseline |
| `CACHE43_val-vast-640_b16_dir14_s0` | DET21 at 640 px + DIR14, NMS IoU 0.3, confidence 0.01; validation only | reserved |
| `TRK33_vast-640_b16_dir14_s0` | CACHE43, frozen TRK22 parameters; DIR14 file hashes pinned in manifest | reserved; validation HOTA unmeasured |
| `DET22_vast-832_b16_dir14_s0` | DET21 recipe at 832 px, batch 16, same generic initialization and seed; fixed DIR14 | training complete (user-provided log 2026-12-12); detector AP not inspected |
| `CACHE44_val-vast-832_b16_dir14_s0` | DET22 at 832 px + the same DIR14, NMS IoU 0.3, confidence 0.01; validation only | completed (user-provided log) |
| `TRK34_vast-832_b16_dir14_s0` | CACHE44, frozen TRK22 parameters; DIR14 file hashes pinned in manifest | val mean HOTA **61.9644**; intra/inter/vis **66.1 / 57.8 / 62.0** (rounded terminal values); dataset unchanged (user report) |
| `CACHE45_test-dets_DET22-832-nms03` | DET22 at 832 px over all eight test videos at 25 fps, NMS IoU 0.3, confidence 0.01 | reserved 2026-12-12 for user-requested final test |
| `CACHE46_test-dirfeat_DET22-832-nms03-DIR14` | Fixed DIR14 features for OOB-filtered CACHE45 detections | reserved; no test score yet |

One row per experiment. Folder = `experiments/<stage>/<ID>_<description>/` (data: `data_prep/`). ★ = part of the current
pipeline (`scripts/paths.py`). § = section in `RESEARCH_LOG.md`. All tracking numbers: **test split, 25 fps,
class-agnostic HOTA** (intraoperative / intracorporeal / visibility), unless marked otherwise.

**Current headline (TRK22, no test leakage): 60.2 / 54.7 / 60.3** — DET07 at NMS 0.3 + DIR02 + HBGM with identity bank and the step 21 fixes, `lost_sec` 7 s, frame-rate-invariant keyframe decisions (step 20), stitching S1 + S2 + S4; everything selected on val, test scored once (step 26). (Previous: TRK16 58.5 / 48.8 / 61.0, TRK15 57.0 / 49.0 / 61.0, TRK13 57.1 / 46.0 / 59.6. Superseded: TRK09-A 55.8 / 46.2 / 58.7, which relied on test-informed choices; §2.10.)

**Targets (paper Table 6):** SurgiTrack FSL 67.3 / 55.2 / 61.6 · SSL 60.2 / 39.4 / 62.8 · ByteTrack 15.8 / 24.7 / 41.5 · Bot-SORT 17.4 / 27.0 / 44.7.

## Data preparation (`data_prep/`)

| ID | Date | What | Key facts | Status |
|---|---|---|---|---|
| `gt_mot/` | 09-24 · 10-01 | TrackEval GT, 3 perspectives × train/val/test | test canary 29994 boxes, 70 / 247 / 916 IDs; train/val regenerated with the label remap (§1.7) | ★ |
| `YD1_misfiled-labels` | 09-25 | YOLO dataset from the shipped labels | includes misfiled VID30/VID31 labels (§1.7) | superseded |
| `YD2_remap` | 10-01 | YOLO dataset, corrected labels (`labels.py`) | train 9 videos, 14231 imgs / 25811 boxes; val 4430 / 7578 | ★ |
| `YD3_remap-neg` | 10-01 | YD2 + 114 tool-free negatives | val identical to YD2 | used by DET05 |
| `YD4_remap-rfs0.2` | 10-25 | YD2 train, repeat-factor sampling t=0.2 | 17541 train images (irrigator image share 2.3 → 5.7%, specimen bag 6.7 → 11.0%); val = YD2 | used by DET06 |
| `YD5_remap-challenge-bal` | 11-23 | YD2 train with challenge-balanced oversampling (`build_yd5.py`): ×3 frames with a reflection / blurred box, ×2 smoke / fouled lens | 14231 → 15741 train images (187 ×3, 1136 ×2); val = YD2 | for plan B1e (TRK27 segment 3) |
| `oob/` | 10-02 | "Out of Body" screen segments (template match) | 60786 test frames (12.0%), 442 segments | ★ |
| `gmc/` | 10-02 | BoT-SORT camera-motion warps (official GMC, sparseOptFlow) | 505290 test frames; 1.3% identity | used by TRK05 |
| `verification/` | 09-26 → | dataset check vs official repo, remap check videos, dataset snapshots | misfiled labels found; dataset unchanged in every snapshot pair | — |

## Detector (`experiments/det/`)

| ID | Date | Setup | Result | Status | § |
|---|---|---|---|---|---|
| `DET01_yolo11m-640_misfiled` | 09-25 | YOLO11m 640, batch 16, YD1 | test AP50 0.899 (class-agnostic) | superseded (bad labels) | 6 |
| `DET02_yolo11m-832_aborted-oom` | 09-25 | 832 px, batch 16 | OOM; silently fell back to batch 4; killed, no weights | aborted | 2.6 |
| `DET03_yolo11m-832-neg_misfiled` | 09-25 | 832, batch 8, + negatives, YD1 | test AP50 0.885 | superseded | 6 |
| `DET04_yolo11m-640_remap` | 10-01 | as DET01, YD2 | val mAP50 0.789; test AP50 0.896, ceiling recall 0.945; val tracking HOTA 63.68 (TRK13) | chosen 10-02 *on test* (§2.10); superseded by DET07 in TRK13 | 6 |
| `DET05_yolo11m-832-neg_remap` | 10-01 | as DET03, YD3 | val mAP50 0.795; test AP50 0.897 (tie) | not chosen | 6 |
| `DET06_yolo11m-640_remap-rfs0.2` | 10-25 | DET04 recipe on `YD4_remap-rfs0.2` (repeat-factor sampling t=0.2: rare-tool images repeated, 14231 → 17541) | val mAP50-95 **0.464** (DET04 0.450), mAP50 0.805; irrigator AP50 0.552 (recall 0.409), specimen bag 0.699 (0.592); test AP50 0.894. 38 epochs, best 23, 2.0 h | val-selected detector, but **rejected after tracking** (TRK11) | 6 |
| `DET07_yolo11l-640_remap` ★ | 10-25 | DET04 recipe with YOLO11l (25.4M params) on YD2 | val mAP50-95 0.463, mAP50 0.792; irrigator 0.488 (0.428), specimen bag 0.667 (0.640). 54 epochs, best 39, 2.9 h. **Val tracking HOTA 63.98 (best of DET04–07; DET05 63.95, DET04 63.68, DET06 61.40)** | **selected in TRK13** (val tracking) | 6 |
| `DET08_yolo11l-832-b16_aborted-oom` | 11-03 | DET07 recipe (YOLO11l, YD2, 60 ep, patience 15) at **832 px, batch 16** (`TRK18…/run_step19.sh`) | **CUDA out of memory after 13 s** (11.2 of 11.6 GiB in use, +338 MiB requested); stopped, nothing changed (OOM rule) | aborted; next attempt gets a new ID | 6 step 19 |
| `DET09_yolo11l-832_remap` | 11-04 | DET08 with **batch 8** (effective batch 64 via accumulation, as DET07) | val mAP50-95 0.458 (DET07 0.462), R 0.756 (0.776); 38 epochs, best 23, 3.5 h. **Val tracking 63.56 vs DET07 66.83** | rejected (TRK18) | 6 step 19 |
| `DET10_b1a-smoke_s0` | 11-23 | DET07 recipe + procedural **smoke** augmentation (`--degrade smoke`, p 0.25; plan B1a; TRK27 seg 1) | val mAP50 0.805 / mAP50-95 0.461 (DET07 0.791 / 0.462); 57 epochs, best 42, 3.1 h. Subset AP (CACHE27, NMS 0.3): smoke class-wise mAP50 77.2 (DET07 80.9), class-agnostic 94.9 (94.8); tracking at S0 params 64.36 (S0 67.01) | **screen fail** (smoke −3.7, agnostic +0.1; bar +0.5) | 6 step 30 |
| `DET11_b1b-specular_s0` | 11-23 | DET07 recipe + procedural **specular** augmentation (`--degrade specular`; plan B1b) | val mAP50 0.794 / mAP50-95 0.456; 42 epochs, best 27, 2.3 h. Subset AP (CACHE28): all mAP50 80.7 (80.5), clean 85.8 (80.6; agnostic 96.4 vs 96.5); tracking at S0 params 64.25 | **screen pass** (no harm) → enters B1e | 6 step 30 |
| `DET12_b1c-blur_s0` | 11-24 | DET07 recipe + procedural **blur** augmentation (`--degrade blur`; plan B1c; TRK27 seg 2) | val mAP50 0.783 / mAP50-95 0.465 (DET07 0.791 / 0.462); 50 epochs, best 35, 2.75 h. Subset AP (CACHE32): overall class-wise 79.16 (−1.30), class-agnostic 92.01 (+0.02), clean agnostic +0.28; tracking at S0 params 61.50 (VID30 58.0) | **screen fail** (overall class-wise −1.30 vs bar −0.5; scissors alone contributes −1.36, agnostic +0.02: noise-driven, see log) | 6 step 30 |
| `DET13_b1d-fouling_s0` | 11-24 | DET07 recipe + procedural **fouled-lens** augmentation (`--degrade fouling`; plan B1d) | val mAP50 0.801 / mAP50-95 0.463; 50 epochs, best 35, 2.75 h. Subset AP (CACHE33): overall class-wise 81.08 (+0.63), agnostic +0.55, clean agnostic +0.70; tracking at S0 params 64.38 | **screen pass** → enters B1e | 6 step 30 |

## Direction estimator (`experiments/dir/`)

| ID | Date | Setup | Result | Status | § |
|---|---|---|---|---|---|
| `DIR01_fsl_pad050_letterbox` | 10-14 | EfficientNet-B0 + attention (8 dirs) + operator head; FSL weighted CE; pad 0.5, letterbox; batch 32 | test grasper operator mAP **71.9** (MSLH 98.2 / ASRH 92.9 / MSRH 24.7; paper 81.2); val 86.6; consistency t−1 93.6 (paper 91.0) | ★ | 6 |
| `DIR02_fsl_pad050_letterbox_wcbal` ★ | 10-25 | DIR01 + loss weights balanced within each class (grasper MSRH 6.7× instead of 0.56×), capped 10 | val 86.9 (MSRH 64.8) · test 72.7 (MSRH 28.7). **Val tracking HOTA on DET07: 64.72 (best of DIR01–04: 63.98 / 64.72 / 64.51 / 64.22)** | **selected in TRK13** | 6 step 9 |
| `DIR03_fsl_pad050_letterbox_wcbal_geom` | 10-25 | DIR02 + box geometry added to the attention keys (P(θ \| B)) | val **87.5** (MSRH 65.8, val-selected) · test 71.1 (MSRH 23.4); ASRH/MSRH pair separation 35.2% (DIR01 49.4%) | rejected: worse features | 6 step 9 |
| `DIR04_fsl_pad100_letterbox_wcbal_geom` | 10-25 | DIR03 + pad 1.0 | val 87.2 (MSRH 65.6) · test 72.4 (MSRH 27.4); pair separation 57.0%, long-range consistency 72.4 | no clear gain | 6 step 9 |
| `DIR05_fsl_pad050_letterbox_wcbal_attnimg` | 11-16 | DIR02 recipe with **Q, K, V all projected from the image** (`--attn image`; paper §4.3.2 wording; step 25) | val grasper mAP 86.1 (MSRH 64.3), best epoch 3 of 23; features high-dimensional. Val tracking 64.82 vs DIR02 67.01 (TRK23). No test metrics | rejected | 6 step 25 |
| `DIR06_b2-supcon0.1_s0` | 11-23 | DIR02 recipe + SupCon λ 0.1 (plan B2; TRK27 seg 1), seed 0 | val grasper mAP 86.6; 0.30 h. Val tracking at S0 params 62.48 (intracorp AssA 46.9 vs 67.7); grid max 63.69 | λ 0.1 chosen over 0.5; B2 **rejected** | 6 step 30 |
| `DIR07_b2-supcon0.5_s0` | 11-23 | DIR02 recipe + SupCon λ 0.5, seed 0 | val grasper mAP 87.6; 0.56 h. Val tracking at S0 params 61.70 (intracorp AssA 42.4) | not chosen (λ rule) | 6 step 30 |
| `DIR08_b2-supcon-sel_s1` | 11-23 | as DIR06, seed 1 | val grasper mAP 85.5; S0 params 63.69, grid max 65.19 | B2 rejected | 6 step 30 |
| `DIR09_b2-supcon-sel_s2` | 11-23 | as DIR06, seed 2 | val grasper mAP 87.6; S0 params 59.53, grid max 64.13 | B2 rejected | 6 step 30 |
| `DIR10_b3-gfz_s0` / `DIR11_b3-gfz_s1` / `DIR12_b3-gfz_s2` | 11-23 | DIR02 recipe with gradual freezing (GFz + auto-RGN; plan B3; seeds 0–2) | val grasper mAP 84.6 / 83.4 / 83.9 (DIR02 86.9); 33 / 27 / 52 epochs, 8 of 9 backbone blocks frozen; 0.40 / 0.33 / 0.63 h | B3 **rejected** (grid max mHOTA 65.46 vs 67.01, intracorp HOTA −3.5, grasper mAP below parent) | 6 step 30 |
| `_aborted_2026-11-23_DIR06_duplicate-launch` | 11-23 | first DIR06 attempt; segment 1 launched twice, two copies wrote the same folder | ~2 epochs, mixed checkpoints and logs | aborted, unused | 6 step 30 |

## Caches (`experiments/cache/`)

| ID | Date | Content | Size | Status |
|---|---|---|---|---|
| `CACHE01_test-dets_DET04` | 10-02 | DET04 on every test frame (25 fps), conf ≥ 0.01, fp16 | 505290 frames, 5.73M boxes (1.51M after OOB filter) | superseded by TRK13 pipeline |
| `CACHE02_test-dirfeat_DET04-DIR01` | 10-14 | DIR01 features (256-d) + operator probs for every OOB-filtered CACHE01 box | 1,513,047 rows, aligned with `load_dets` | superseded by TRK13 pipeline |
| `CACHE03_val-dets-dirfeat_DET04-DIR01` | 10-15 | DET04 + DIR01 on val annotated frames (1 fps) | VID110 4591, VID30 10198 boxes | superseded by TRK13 pipeline |
| `CACHE04_test-dets_DET06` | 10-26 | DET06 on every test frame, same settings as CACHE01 | 505290 frames | not adopted |
| `CACHE05_test-dirfeat_DET06-DIR01` | 10-26 | DIR01 features for CACHE04 (OOB-filtered) | done | not adopted |
| `CACHE06_val-dets-dirfeat_DET06-DIR01` | 10-26 | DET06 + DIR01 on val (1 fps) | VID110 4389, VID30 8849 dets | not adopted |
| `CACHE07_val-dets-dirfeat_DET05-DIR01` | 10-26 | DET05 (832 px) + DIR01 on val | TRK13 R1 | — |
| `CACHE08_val-dets-dirfeat_DET07-DIR01` | 10-26 | DET07 + DIR01 on val | TRK13 R1 | — |
| `CACHE09_val-dets-dirfeat_DET07-DIR02` ★ | 10-26 | DET07 + DIR02 on val | TRK13 R2 (winner) | ★ |
| `CACHE10_val-dets-dirfeat_DET07-DIR03` | 10-26 | DET07 + DIR03 on val | TRK13 R2 | — |
| `CACHE11_val-dets-dirfeat_DET07-DIR04` | 10-26 | DET07 + DIR04 on val | TRK13 R2 | — |
| `CACHE12_test-dets_DET07` ★ | 10-26 | DET07 on every test frame (25 fps), conf ≥ 0.01 | 505290 frames | ★ |
| `CACHE13_test-dirfeat_DET07-DIR02` ★ | 10-26 | DIR02 features for CACHE12 (OOB-filtered) | 512 MB | ★ |
| `CACHE14_val-dets-dirfeat_DET07tta-DIR02` | 11-03 | DET07 with test-time augmentation (`cache_val.py --augment`) + DIR02 on val | TRK17 candidate C1 | rejected (TRK17) |
| `CACHE15_val-dets-dirfeat_WBF-DET05-DET07-DIR02` | 11-03 | WBF (`wbf.py`, IoU 0.55) of the CACHE07 + CACHE09 boxes, DIR02 features recomputed | TRK17 candidate C2 | rejected (TRK17) |
| `CACHE16_val-dets-dirfeat_WBF-DET04-05-06-07-DIR02` | 11-03 | WBF of the CACHE03 / 07 / 06 / 09 boxes (DET04–07), DIR02 features recomputed | TRK17 candidate C3 | rejected (TRK17) |
| `CACHE17_val-dets-dirfeat_DET09-DIR02` | 11-04 | DET09 @ 832 + DIR02 on val | TRK18 candidate | rejected (TRK18) |
| `CACHE18_val-dets-dirfeat_DET07-nms03-DIR02` | 11-16 | DET07 at **NMS IoU 0.3** (paper §4.2; `cache_val.py --iou 0.3`) + DIR02 on val | TRK21 NMS check (+0.15 val on both bases) | **live val cache** (NMS 0.3 adopted, step 24) |
| `CACHE21_val-dets-dirfeat_DET07-nms03-DIR05` | 11-16 | DET07 at NMS 0.3 + DIR05 on val | TRK23 candidate | rejected (TRK23) |
| `CACHE19_test-dets_DET07-nms03` | 11-16 | DET07 over all 8 test mp4s at 25 fps, **NMS 0.3**, conf 0.01 (`cache_dets.py --iou 0.3`; 33 min) | TRK22 final test | **live** (headline) |
| `CACHE20_test-dirfeat_DET07-nms03-DIR02` | 11-16 | DIR02 features for CACHE19 (OOB frames dropped; `cache_dirfeat.py`; 6 min) | TRK22 final test | **live** (headline) |
| `CACHE22_val-cmc-masked` | 11-23 | Camera-motion warps between consecutive val sequence frames (`cache_cmc.py`): sparse GFTT+LK+RANSAC similarity (+ inlier ratio) and masked ECC (Euclidean); 0.5× res, CACHE18 detections (conf ≥ 0.1) and HSV V > 0.95 masked | 4430 frames, 292 KB; median inlier ratio 0.35 / 0.41 (VID110 / VID30); ECC converged 100% / 99.6% | used by TRK24 A1 (rejected) |
| `CACHE23_val-dets-dirfeat_DET07-nms03-DIR06` … `CACHE26_…-DIR09` | 11-23 | DET07 at NMS 0.3 + DIR06 / DIR07 / DIR08 / DIR09 on val (plan B2) | 4 caches, ~1.3 min each | B2 rejected |
| `CACHE27_val-dets-dirfeat_DET10-nms03-DIR02`, `CACHE28_…_DET11-nms03-DIR02` | 11-23 | DET10 / DET11 at NMS 0.3 + DIR02 on val (plan B1a / B1b screens) | 2 caches | screens |
| `CACHE29_…_DET07-nms03-DIR10` … `CACHE31_…-DIR12` | 11-23 | DET07 at NMS 0.3 + DIR10 / DIR11 / DIR12 on val (plan B3) | 3 caches | B3 rejected |
| `CACHE32_…_DET12-nms03-DIR02`, `CACHE33_…_DET13-nms03-DIR02` | 11-24 | DET12 / DET13 at NMS 0.3 + DIR02 on val (plan B1c / B1d screens) | 2 caches | screens |

## Tracking (`experiments/track/`)

| ID | Date | Tracker | Test HOTA (intraop / intracorp / vis) | Notes | § |
|---|---|---|---|---|---|
| `TRK01_gt-perfect` | 09-24 | GT fed back as predictions | 100 / 100 / 100 | harness validation | 1.3 |
| `TRK02_gtdet-sort` | 09-25 | SORT on GT boxes, annotated frames only (1 fps) | 15.0 / 21.0 / 37.1 | shows association is the problem; 25 fps protocol | 1.4–1.5 |
| `TRK03_bytetrack` | 10-02 | official ByteTrack, defaults, CACHE01 (OOB dropped) | 17.3 / 27.9 / 45.0 | paper 15.8 / 24.7 / 41.5 — reproduced | 6 |
| `TRK04_bytetrack-keepoob` | 10-02 | as TRK03, OOB detections kept | 17.3 / 27.9 / 45.0 | OOB filter has no effect at ByteTrack's thresholds | 6 |
| `TRK05_botsort` | 10-02 | official BoT-SORT, defaults, GMC from `gmc/` | 16.5 / 26.2 / 43.4 | paper 17.4 / 27.0 / 44.7 — reproduced | 6 |
| `TRK06_hbgm-B-defaults` | 10-15 | HBGM (`hbgm.py`), `DEFAULTS`, CACHE01–03 | 40.4 / 39.9 / 55.1 (val 1 fps: 63.6 / 57.6 / 62.3) | protocol B | 6 |
| `TRK07_hbgm-grid-protocols-A-D` | 10-15 | pre-registered 486-config grid on val and test (§2.9) | **A (headline) 45.4 / 44.0 / 57.7** · C 47.5 / 46.2 / 57.2 · D (upper bound) 48.4 / 46.7 / 57.4 | `results/protocols.json` | 2.9, 6 |
| `TRK08_hbgm-idbank-dev` | 10-25 | HBGM + intraop identity bank (dev): `off` control, `bank` v1, `bank_mig`, `bank_merge` (final), all at B settings | final `bank_merge` 54.6 / 42.6 / 57.6 (val mean 61.97) vs B 40.4 / 39.9 / 55.1 | `notes.md`; fixes found via test diagnostics (ANA02) — disclosed | 6 |
| `TRK09_hbgm-idbank-grid-protocols-A-D` | 10-25 | pre-registered 486-config grid with `--bank` (§2.9 second round) | **A (headline) 55.8 / 46.2 / 58.7** · C 54.6 / 46.8 / 58.5 · D (upper bound) 56.2 / 47.5 / 58.9 | **current best**; `results/protocols.json`; intraop #IDs 101 (GT 70) | 2.9, 6 |
| `TRK10_hbgm-idbank-birth-dev` | 10-25 | TRK09-A + bank-guided birth from low/mid-conf detections, birth_conf 0.1–0.6 (**val only**) | best val mean 62.83 (0.5) vs **63.68 without** | rejected on val; test not run; `notes.md` | 6 |
| `TRK11_hbgm-idbank-DET06-protocolA` | 10-26 | TRK09 method (bank) on DET06 detections: val grid → protocol A once on test (`run_pipeline.sh`) | val (A) 61.40 vs TRK09 63.68 · **test A 53.6 / 41.0 / 56.0** (TRK09 55.8 / 46.2 / 58.7) | rejected: worse on val and test; DET04 stays | 6 |
| `TRK12_hbgm-idbank-ensemble-dev` | 10-26 | TRK09-A + cost ensembles from paper Table 5 (`vote`, `wav` λ 0.25/0.5/0.75; our design of the vote), **val only** | all within 0.4 mean HOTA of wavg (63.34–63.74 vs 63.68) | val saturated at 1 fps (18/18 IDs) → cannot discriminate; test not run; `notes.md` | 6 |
| `TRK13_clean-reselection` | 10-26 | **No-leakage re-selection** (step 14, scripted): detector (DET04–07) then estimator (DIR01–04) by val tracking HOTA; winner DET07 + DIR02 scored once on test | **57.1 / 46.0 / 59.6** (val 64.72; DetA 67.9; intraop #IDs 98) | headline until TRK15 (its base config); `summary.json`, `final_test/` | 2.10, 6 |
| `TRK14_fps-study_TRK13` | 11-01 | Headline model (TRK13 config, unchanged) with the tracker at **1 fps and 5 fps** (and 25 fps as a reproduction check); `run_hbgm.py --stride` | 1 fps **58.4 / 50.8 / 60.1** · 5 fps **59.3 / 49.5 / 60.2** · 25 fps 57.1 / 46.0 / 59.6 (= TRK13); intraop #IDs 74 / 84 / 98 (GT 70) | analysis (paper Fig. 4 analogue); headline stays 25 fps by pre-registered rule; `notes.md` | 6 step 15 |
| `TRK15_hbgm-classcons-stitch` | 11-03 | TRK13 tracker config (fixed) + **class consensus** (`hbgm.py cls_pen`) + **offline tracklet stitching** (`stitch.py`: S1 visibility gap closing, S3 intraop capacity merge, S2 intracorp re-join); 224-config val grid → val winner → test once (`run_step16.sh`, `grid_stitch.py`) | **57.0 / 49.0 / 61.0** (val 66.64 vs 64.72; winner S1 3 s same-class + S2 30 s; class consensus and S3 not selected; intracorp #IDs 715 → 446) | headline until TRK16 (its base); `selection.json`, `final_test/`, `notes.md` | 6 step 16 |
| `TRK16_stitch-operator-grasper` | 11-03 | TRK15 winner (fixed) + **S4 operator relabel** of grasper identities (`stitch.py st_op`: grasper intraop ID = consensus operator MSLH / ASRH / MSRH from the direction estimator; 1:1 in every training video); 7-config val grid → test once (`run_step17.sh`, `grid_stitch.py --grid step17`) | **58.5 / 48.8 / 61.0** (val 66.83 vs 66.64; winner st_op 0.2, unit vis; intraop AssA 48.0 → 50.4; intracorp −0.2 from segment splits) | headline until TRK22; `selection.json`, `final_test/`, `notes.md` | 6 step 17 |
| `TRK17_det-tta-wbf_valsel` | 11-03 | **Val only.** Detection without retraining: C0 DET07, C1 DET07 + TTA, C2 WBF(DET05, DET07), C3 WBF(DET04–07); each scored as the max over the 486 base grid with the TRK16 post-processing fixed (`run_step18.sh`, `select_candidates.py`) | — (no test run). Val: **C0 66.83** · C1 64.92 · C2 64.39 · C3 64.21 | **rejected: DET07 stays**. TTA adds recall but more false/duplicate boxes (intracorp AssA 66.2 → 56.8); WBF adds precision/LocA but loses recall (69.2 vs 71.9); `selection.json` | 6 step 18 |
| `TRK18_det-832_valsel` | 11-03 | **Val only.** YOLO11l @ 832 (DET08 OOM at batch 16 → DET09 at batch 8) vs DET07, same protocol as TRK17 (max over the 486 base grid, TRK16 post-processing fixed) | — (no test run). Val: **DET07 66.83** vs DET09 63.56 | **rejected: DET07 stays**; `selection.json` | 6 step 19 |
| `TRK19_rate-invariant-hbgm_valcheck` | 11-08 | **Val only.** TRK16 config + **frame-rate-invariant HBGM** (`hbgm.py kf_sec` 1.0: identity decisions on 1 s keyframes; `ema_sec`: per-second EMA). Checks: C1 1 fps regression, C2 val×25 (frames repeated, `run_hbgm.py --repeat`) (`run_step20.sh`, `rate_check.py`) | — (no test run). Val 66.83 at 1 fps (byte-identical to TRK16) and on val×25; report only: TRK16 tracker on val×25 62.63 | **adopted** for the next final evaluation (design-based; real 25 fps effect unmeasured); `summary.json`, `notes.md` | 6 step 20 |
| `TRK20_hbgm-fixes_valcheck` | 11-15 | **Val only.** Step 21's HBGM fixes (commit `deab695`: A max-cardinality assignment, B Lost expiry before association, C fresh child IDs on parent change) on the fixed TRK16 + RI config; variants by reverting each fix (`run_step22.sh`, `verify_fixes.py`) | — (no test run). Val: OLD 66.83 (= TRK16, gate) · **NEW 64.30** · NEW − B 66.84. All of the drop is B: the old code's effective Lost window was 6 s at 1 fps vs 5.04 s at 25 fps | **waiting for user decision**; `summary.json`, `notes.md` | 6 step 22 |
| `TRK21_paper-findings_valcheck` | 11-16 | **Val only, report only.** Remaining `PAPER_VALIDATION.md` findings at the fixed TRK16 + RI config on bases NEW and NEW − B: `hbgm.py rec_lost` (5a), `eq11_all` (5b), DET07 at NMS 0.3 (CACHE18); DIR02 feature spectrum (`run_step23.sh`, `verify_findings.py`) | — (no test run). Δ val: rec_lost −2.41 / −1.63, eq11_all −0.05 / −0.51, **NMS 0.3 +0.15 / +0.15**; DIR02 features effectively 3-d | NMS 0.3 recommended (adoption = user decision; needs a new test cache); `summary.json`, `notes.md` | 6 step 23 |
| `TRK22_lost-sec_valsel` ★ | 11-16 | **Val only.** `lost_sec` ∈ {3 … 20} s for the pipeline with step 21 fixes A+B+C, TRK16 config + RI, DET07 at NMS 0.3 (CACHE18, adopted) (`run_step24.sh`, `select_lost_sec.py`) | **60.2 / 54.7 / 60.3** (step 26, test once; intraop IDs 72, GT 70). Val: **7 s 67.01** (6 s 66.99, paper 5 s 64.44, 10 s 62.18); shape driven by VID30 | **headline** (`paths.PIPELINE` = `paths.HEADLINE`); `selection.json` (`test`), `final_test/`, `run_step26_final.sh` | 6 steps 24, 26 |
| `TRK23_dir-image-attn_valsel` | 11-16 | **Val only.** DIR05 (Q, K, V from the image) vs DIR02, each scored as the max over the 486 base grid with the TRK22 pipeline otherwise fixed (`run_step25.sh`, launched by the user; `report_step25.py`) | — (no test run). Val: **DIR02 67.01** (its best = the TRK13 config) vs DIR05 64.82 | **rejected: DIR02 stays**, pipeline unchanged; `summary.json`, `selection.json`, `notes.md` | 6 step 25 |
| `TRK24_planA_assoc_valsel` | 11-23 | **Val only.** EXPERIMENT_PLAN v2 Phase A on S0 (TRK22 pipeline): A1 CMC (CACHE22; sparse τ 0.3/0.5, ECC), A2 BYTE τ_h × τ_l + operator veto, A3 confidence-gated embedding update (Deep OC-SORT), A5a GSI (G 0.4/1/2 s); A4 n/a (in S0). Greedy, plan v2 §4 acceptance rule (`plan_phaseA.py`, registry `experiments/plan_registry.jsonl`) | — (no test run). Val mHOTA, S0 67.01: best of A1 66.96 · A2 67.01 (+0.001, no target gain) · A3 66.27 · A5a 67.01 (+0.000) | **all rejected; SA = S0**, pipeline unchanged; `summary.json`, `notes.md` | 6 step 27 |
| `TRK25_planA5b_linker_valsel` | 11-23 | **Val only.** Plan A5b: learned appearance-free linker (`linker.py`: logistic regression on junction geometry, border, velocity, log gap and class; trained on 193 train-GT junctions with gap > 30 s, LOVO AUC 0.917) as stitching step S5 (`st_link` ∈ {0.5, 0.7, 0.9}) on S0 | — (no test run). Val mHOTA 67.052 (S0 67.010); target AssA intracorp+intraop +0.13; intracorp IDs 76 → 72 | **neutral** (below the +0.5 bar): not stacked, revisit at FINAL; only 6 of 47 predicted long-gap junctions score ≥ 0.5; `summary.json`, `notes.md` | 6 step 28 |
| `TRK26_planC2_gallery_valsel` | 11-23 | **Val only.** Plan C2 on S0: recovery uses a gallery of the K best-confidence detection features (K 5/10/20 × max / top-3 similarity) plus an operator gate (A2's rule); `hbgm.py gal_k` | — (no test run). All 6 configs identical: val mHOTA 67.160 (S0 67.010), intraop IDSW 114 → 113. Diagnostic: operator gate alone 67.162, IDSW 111 | **neutral** (IDSW −0.9% < 5%): the gallery has no effect, the operator gate is the active part; revisit at FINAL; `notes.md` | 6 step 29 |
| `TRK27_planB_valsel` | 11-23 → | **Val only. Planned, user-launched.** Plan Phase B in 3 resumable segments (`run_step30_seg{1,2,3}.sh`, `stop_segment.sh`; evaluation and pre-registered decisions `plan_phaseB.py`): B2 SupCon (DIR06–09), B3 gradual freezing (DIR10–12), B1a–d degradation screens (DET10–13), B1e union + YD5 balanced (DET14–16); caches CACHE23–36 | — (no test run). **Segments 1–2 done** (7.1 + 7.0 h): B2 SupCon **rejected**; B3 GFz **rejected** (grid max mHOTA −1.55, intracorp −3.5); screens: B1a fail, B1b pass, B1c fail (noise-driven), B1d pass. `decisions/`, `eval/` | segment 3 next (B1e = specular + fouling + balanced sampling) | 6 step 30 |
| `TRK28_planB-det-grid_diag` | 11-24 | **Val only, report only.** Step 31 diagnostic: DET10–13 (B1a–d) + DIR02 at their own 486-config grid maximum (`plan_phaseB.py eval --grid`, `diag_det_grid.py`) and lost_sec 5–8 s; S0 check exact | all four below S0 at grid max: 65.04 / 64.31 / 64.33 / 64.66 vs 67.01, intracorp HOTA −4.2 to −6.0 (VID30 only); aHOTA +0.3 to +1.4 | no decision (diagnostic); no control detector exists; `notes.md`, `summary.json` | 6 step 31 |

## Analysis (`experiments/analysis/`)

Code-validation update (2026-11-15): ANA05 implements three HBGM correctness fixes. Historical tracking scores below/above retain their original code provenance; the corrected tracker has not been benchmarked on dataset validation or test.

| ID | Date | Of | Finding | § |
|---|---|---|---|---|
| `ANA05_hbgm-priority-fixes` | 11-15 | Synthetic audit of `hbgm.py`; no dataset inputs | Fixed bank hierarchy, expiry ordering, and threshold-aware assignment. Focused suite: 15 tests pass; original audit: 7/7 pass/fail becomes 11/3. Remaining failures are recovery/exchange scope. `before.json`, `after.json`, `notes.md`; dataset metrics unmeasured | 6 step 21 |
| `ANA01_errors_TRK07-A` | 10-25 | TRK07 config A | re-entry recovery 59.7%; 87/154 failures re-use an older fragment of the same tool; only 46.5% of GT boxes on their tool's dominant ID. Train/val GT: intraop IDs per class = grasper 3, others 1 | 6 |
| `ANA02_overflow-diagnosis_TRK08-bank-v1` | 10-25 | TRK08 `bank` | half of all hook boxes (and 44–46% of bipolar / specimen bag) were on overflow intraop IDs that stuck for life → overflow migration + Lost-holder merge | 6 |
| `ANA03_errors_TRK09-A_val` | 10-25 | TRK09 config A, **val** | val intraop association ≈ solved (18/18 IDs, 1.4% on wrong IDs); the loss is coverage: 17.8% of GT boxes not output (irrigator 72%, specimen bag 42%). 53% detector misses / < 0.1, 44% detections at 0.1–0.7 that cannot start a track. 1 fps val cannot show test's 25 fps ID inflation | 6 |
| `ANA04_generalization_TRK15-16` | TRK15 / TRK16 post-processing | **Val only:** fixed TRK13 config ± S1+S2 ± S4 on all 7 val caches (DET04–07 × DIR01–04): stitching helps on 7/7 (+0.49 to +2.31 mean HOTA), S4 on 6/7 (−0.01 on DIR03 to +0.82). Cross-video: all val gain comes from VID30 (VID110 unchanged). (A per-video test breakdown made here is withdrawn as a test diagnostic, §2.10 item 7) | 6 step 17 |
