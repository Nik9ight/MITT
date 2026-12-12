# SurgiTrack Reproduction — Research Log

**Goal:** Reproduce the metrics from SurgiTrack (Nwoye & Padoy, *Medical Image Analysis* 2025,
[arXiv 2405.20333](https://arxiv.org/abs/2405.20333)) on CholecTrack20, then improve on them.

Started 2026-09-24. Last updated 2026-11-16. Machine: RTX 4070 (12GB), 28 cores, 62GB RAM.

> **Headline (2026-11-16, no test leakage): TRK22 = 60.2 / 54.7 / 60.3** test HOTA (intraoperative / intracorporeal / visibility), i.e.
> 89% / 99% / 98% of the paper's SurgiTrack FSL 67.3 / 55.2 / 61.6. Intraop IDs 72 (GT 70; FSL 72). Pipeline: DET07 at NMS 0.3 + DIR02 + HBGM
> with the bank and step 21 fixes, `lost_sec` 7 s, frame-rate-invariant keyframe decisions (step 20), stitching S1 + S2 + S4. Selected
> on val (67.01); test scored once (step 26). Previous headline TRK16 58.5 / 48.8 / 61.0.

> **Code update (2026-11-15):** step 21 / ANA05 fixes bank parent consistency, Lost expiry ordering, and gated assignment.
> Synthetic regressions pass; dataset metrics for the corrected tracker are unmeasured. Previous experiment outputs remain historical.
> **Step 22 (TRK20, 2026-11-15, val only):** the corrected tracker scores 64.30 on val vs 66.83. The whole drop comes from the expiry fix,
> which shortens the effective Lost window at 1 fps from 6 s to the paper's 5 s. Waiting for a user decision; no test run.

> **Previous benchmark status (2026-11-08) — details in §4.**
> **Headline, no test leakage: TRK16 = 58.5 / 48.8 / 61.0** test HOTA (intraoperative / intracorporeal / visibility) vs the paper's
> SurgiTrack FSL 67.3 / 55.2 / 61.6 (87% / 88% / 99%). Pipeline: DET07 (YOLO11l) + DIR02 (direction estimator) + HBGM with
> identity bank (TRK13) + offline tracklet stitching (step 16) + operator-keyed grasper identity (step 17). Everything was
> selected on val; test was scored once per step. Baselines reproduced (ByteTrack, Bot-SORT).
> The remaining gap is mostly intraoperative identity: 58.5 vs 67.3, with 100 IDs vs 70 GT at 25 fps. At 1 fps the TRK13 model already gets 74
> (TRK14, analysis only). Intracorp is at 48.8 vs 55.2.
> Step 20 (TRK19, val only): HBGM made frame-rate invariant by design (identity decisions on a 1 s keyframe schedule, per-second EMA).
> Adopted for the next final evaluation; not yet scored on test (test only when the user asks).

> **Workspace reorganised (2026-10-25).** Experiments now have IDs and live in stage folders. See `README.md` (map) and
> `EXPERIMENTS.md` (registry). Entries below written before that date cite old paths; they map as follows (full list:
> `meta/reorg_manifest_2026-10-25.json`). Every stored result was re-verified bit-for-bit after the move.
>
> | old path | new path |
> |---|---|
> | `gt/` · `oob/` · `gmc/` | `data_prep/gt_mot/` · `data_prep/oob/` · `data_prep/gmc/` |
> | `yolo/` · `yolo_remap/` · `yolo_remap_neg/` | `data_prep/yolo_datasets/YD1_misfiled-labels/` · `YD2_remap/` · `YD3_remap-neg/` |
> | `runs/yolo11m_640` · `_832` · `_832neg` | `experiments/det/DET01_…` · `DET02_…_aborted-oom` · `DET03_…` (Runs 1, –, 2) |
> | `runs/yolo11m_640_remap` · `_832neg_remap` | `experiments/det/DET04_yolo11m-640_remap` (Run 1R ★) · `DET05_…` (Run 2R) |
> | `runs/direction/fsl_pad050_letterbox` | `experiments/dir/DIR01_fsl_pad050_letterbox` |
> | `dets/yolo11m_640_remap` · `dirfeat/…` · `dets_val/…` | `experiments/cache/CACHE01_test-dets_DET04` · `CACHE02_…` · `CACHE03_…` |
> | `trackers/…/Perfect` · `GTdet-SORT` · `ByteTrack` · `ByteTrack-keepOOB` · `BoT-SORT` · `SurgiTrack-B` | `experiments/track/TRK01` … `TRK06` |
> | `trackers_grid/` | `experiments/track/TRK07_hbgm-grid-protocols-A-D/` |
> | `analysis/errors_A.json` | `experiments/analysis/ANA01_errors_TRK07-A/` |
> | `TrackEval/` · `cholectrack20_repo/` · `ref/ByteTrack`, `ref/BoT-SORT` · `yolo11m.pt` | `external/…` · `external/pretrained/` |
> | `snapshots/` · `remap_check/` · `dataset_verification.json` | `data_prep/verification/…` |

> **Read first (2026-10-01):** two of the dataset's label files are misfiled (§1.7). Every
> validation-split number logged before 2026-10-01 was measured against partly wrong labels.
> Runs 1–2 were also trained on partly wrong labels. The Test split is unaffected. Corrected
> data and retrains are in §6.

---

## 0. Targets

Test split, from the paper's multi-perspective results table.

| Trajectory perspective | SurgiTrack best HOTA | Best published baseline | Detector level (all methods) |
|---|---|---|---|
| Intraoperative | **67.3** (FSL) | 17.4 (Bot-SORT) | DetA ~70.8–71.7 |
| Intracorporeal | **55.2** (FSL) | 27.0 (Bot-SORT) | MOTP ~85 |
| Visibility | **62.8** (SSL) | 44.7 (Bot-SORT) | |

The "+KB" baseline variants (ByteTrack/Bot-SORT/SMILETrack with the knowledge-based algorithm)
reach ~37 HOTA on the intraoperative perspective.

**Ours (2026-11-03):** TRK16 headline 58.5 / 48.8 / 61.0 (DetA ~68, MOTP ~85); TRK15 57.0 / 49.0 / 61.0; TRK13 (before stitching) 57.1 / 46.0 / 59.6; our ByteTrack 17.3 / 27.9 / 45.0 and Bot-SORT
16.5 / 26.2 / 43.4 reproduce the paper's baselines (§6).

---

## 1. Findings

### 1.1 There is no reference implementation — reproduction means reimplementation

`CAMMA-public/surgitrack` is a **project webpage, not a codebase**: a single commit containing
`README.md`, `index.html`, and result images. The README ends with *"Code: Coming soon!"*.

Consequence: every component must be written from the paper — YOLOv7 detection, the
attention-based *originating-direction* module used as an operator proxy for re-ID, and the
harmonizing bipartite matching graph across the three perspectives. There is no reference output
to diff against, so **the paper's published numbers are the only correctness signal**. This drove
the decision to build the evaluation harness first (§2.1).

### 1.2 Ground truth verified against the paper — exact match

Converted the CholecTrack20 annotations to MOTChallenge format and counted:

| Quantity | Paper | Local data |
|---|---|---|
| Test detections | 29994 | **29994** |
| Intraoperative IDs | 70 | **70** |
| Intracorporeal IDs | 247 | **247** |
| Visibility IDs | 916 | **916** |

All four match. This is now the **canary**: any conversion change that stops reproducing these
numbers is wrong. It has already caught one regression (§1.5).

Train: 30647 boxes, 87/222/898 IDs. Val: 4605 boxes, 18/37/127 IDs. *These train/val figures
describe the misfiled label files (§1.7).* **Post-remap canaries** (what conversions must reproduce
now): train 9 videos / 25811 boxes / 78/192/749 IDs; val 7578 boxes / 18/50/211 IDs; test unchanged.

### 1.3 Evaluation harness validated at 100.0

Feeding the ground truth back in as a "perfect tracker" scores **100.0 on HOTA, DetA, AssA, LocA,
MOTA, MOTP and IDF1** with 0 ID switches, and MT equals exactly 70/247/916. The metrics pipeline
is trustworthy.

Two things were required to get there:
- TrackEval uses `np.float` / `np.int` / `np.bool`, all removed in numpy 2.x — patched 19 files.
- `DO_PREPROC` must be **False**. MOT17's default preprocessing deletes "distractor" classes that
  do not exist in this dataset, and would silently drop ground truth.

### 1.4 Association is the entire problem — detection is a commodity

Ran a SORT-style tracker on **ground-truth detections** (i.e. a perfect detector) to isolate
association from detection:

| Perspective | DetA | AssA | HOTA | Paper's OCSORT HOTA |
|---|---|---|---|---|
| Intraoperative | 99.7 | 2.2 | 15.0 | 14.6 |
| Intracorporeal | 99.7 | 4.4 | 21.0 | 23.7 |
| Visibility | 99.9 | 13.8 | 37.1 | 37.0 |

A flawless detector lands within ~2 points of the published baselines. This matches the paper's own
story — its gain is AssA 4.1 → 64.1 and IDF1 9.5 → 81.7, while DetA stays ~70 for every method in
the table.

**Implication for the research direction: improvements must come from association / re-identification.
Effort spent on the detector is very unlikely to move HOTA.**

### 1.5 Protocol: "@ 25 FPS" is the tracker input rate, not the annotation rate

The GT-detection run above produced **15,123 ID switches** against the paper's ~2,900 for OCSORT.
A *perfect* detector cannot have 5x more switches than a real one — unless the two runs see
different numbers of frames.

Measured how far tools actually move between consecutive **annotated** frames:

- median same-track IoU = **0.419**
- **12.8%** of consecutive same-track pairs have **zero** overlap
- only 61% clear the 0.3 association threshold

At genuine 25 FPS this figure would be >0.9. Confirmed directly: annotations have a modal stride of
**exactly 25**, and all 8 test mp4s are **exactly 25.00 fps**.

**Conclusion: the tracker consumes the full 25fps video and is scored on the 1-in-25 annotated
frames.** This reconciles everything — the GT count stays 29994 while the tracker gets 25x more
frames to maintain identity through.

It also explains the dataset's asymmetry, which initially looked like an oversight: **test ships
`.mp4` while train ships 1 FPS frames**, because detector training only needs annotated frames
whereas tracking needs full-rate video.

> **This is load-bearing.** Evaluating by tracking only the annotated frames caps HOTA near 37 and
> would be misread as an implementation bug.

### 1.6 Data traps

| Trap | Detail | Impact |
|---|---|---|
| **Sentinel boxes** | `tool_bbox == [-1,-1,-1,-1]` means "tracked but not localized" (`area` set to full frame, 409920 = 854x480). Exactly **one** in the whole dataset (VID103, Training). | Converters must skip `w<=0 or h<=0`. Test/Val are clean, so eval GT was never affected. Dropping it removes intracorporeal track 5 and visibility track 16. |
| **Resolution mismatch** | `VID111` and `VID92` mp4s are **1920x1080**, but their JSON declares `854x480` like all others. | Boxes are normalized so GT is consistent, but inference on those two must resize to 854x480 or detections land 2.25x wrong. |
| **Misfiled label JSONs** | VID30.json holds VID17's labels; VID31.json holds VID30's; VID31's own labels are not shipped. See §1.7. | **Critical for train/val.** Remapped in `scripts/labels.py`. VID31 is excluded. |
| ~~Missing frames~~ | 337 annotated frames reference images never shipped (318 in VID30, 19 in VID31). | **Reinterpreted (§1.7):** a symptom of the misfiled JSONs, not missing images. After the remap, 0 annotated frames lack a PNG. |
| ~~Unannotated frames~~ | ~3,288 shipped frames carry no annotation (1,969 in VID30 alone). | **Reinterpreted (§1.7):** most were VID30/VID31 frames paired with the wrong JSON, *not* tool-free frames. After the remap, only 114 (VID23) remain as genuine negatives, plus VID31's 3903 frames, which are unlabelled, not tool-free. |
| **"Out of Body" screen (test mp4s)** | The dataset replaces out-of-body footage with **one fixed pixelated screen** captioned "Out of Body". It is pixel-identical across videos. It covers **12.0% of test frames** (60786; VID39 41%, including a 19.8 min tail), in 442 segments (median 4 frames). 65 annotated frames (138 GT boxes, 0.46%) lie on it. Training/val PNGs: only 18 unlabelled VID23 frames. | The detector hallucinates on it (~70 boxes/frame, ~0.9/frame at conf ≥ 0.5). Drop those detections before tracking (`scripts/dets.py`). The 138 GT boxes there are unavoidable misses for every method. See §6 "Detection cache". |
| **Folder name** | Dataset dir is literally `data >` (stray `" >"` in `download.py`'s `local_folder`). | Shell-hostile; always quote. Left unrenamed — dataset is read-only. |

Annotation format notes: `tool_bbox` is **normalized tlwh** (multiply by `video.width/height`).
Boxes legitimately extend past frame borders (x −0.001..1.004, y −0.029..1.100), so clipping is a
choice that alters IoU — currently **not** clipped. The `area` field is **not** the bbox area; ignore it.
`visibility`/`visible` are 1 everywhere and `iscrowd` is 0 everywhere, so there are no ignore regions.

### 1.7 Dataset verification against the official repo — two label files are misfiled (2026-09-26 → 10-01)

**Method.** `verify_dataset.py` (read-only; report in `dataset_verification.json`) checks
the local copy against the official repo `CAMMA-public/cholectrack20` (cloned to `cholectrack20_repo/`):
its README, `DetEval/DATA_FORMAT.md`, and the official TrackEval GT reader
(`TrackEval/trackeval/datasets/cholectrack.py`, class `CholecTrack2DBox`).

**Everything that passed:**

| Check | Result |
|---|---|
| Split membership vs official `VALID_SEQS` / `SEQ_TO_EVAL` (10 / 2 / 8) | ✅ |
| Synapse manifest: 22711 files listed | ✅ 0 missing, 0 zero-byte |
| JSON schema: keys the official reader pops (`tool_bbox`, `score`, `instrument`, 3 track ids), classes 0–6, operators 0–3, no duplicate id within a frame | ✅ |
| Test GT vs README leaderboard: 29994 dets, 70 / 247 / 916 IDs | ✅ exact |
| Totals vs README ("~35K frames, ~65K instances") | ✅ 35009 / 65247 |
| Modal annotation stride 25 in all 20 videos; test mp4s 25.00 fps; max annotated frame < mp4 length; first/mid/last annotated frame decodable | ✅ |
| All Training/Validation PNGs fully decode at 854x480 | ✅ |

**What failed — misfiled ground truth:**

| File | Actually contains | Evidence |
|---|---|---|
| `Validation/VID30/VID30.json` | **VID17's** tool labels | All 1066 frame keys and 1863 records have the same box, class, operator and all 3 track ids as VID17.json. Only phase / bleeding / smoke / stainedlens flags differ. Its boxes fit VID17's images, not VID30's. |
| `Training/VID31/VID31.json` | **VID30's** labels | Its 2717 frame keys equal VID30's 2717 PNGs 1:1. Its boxes fit VID30's images, not VID31's. The user verified this manually on all frames (`remap_check/VID30_remap_check_5fps.mp4`, side-by-side). |
| VID31's own labels | **not shipped** | None of the 20 JSONs fits VID31's 3903 PNGs. |

VID30.json may be a hybrid. Its per-frame phase/bleeding flags agree with VID31.json (VID30's true
labels) more than VID17's do: phase 0.81 vs 0.21, bleeding 0.985 vs 0.84. That is weak evidence,
since VID31.json is almost all phase 1. Either way, its *tool* annotations are VID17's.

**Upstream status.** Issue [#10 "Annotation mismatch"](https://github.com/CAMMA-public/cholectrack20/issues/10)
(opened 2026-04-22) independently reports the VID31→VID30 part. The maintainer replied "We are working on
this. Just ignore VID30 for now." It is still open as of 2026-10-01, and there has been no repo commit
since 2026-02-21. The VID30.json = VID17 part is **not** reported there. Other issues are not relevant:
- #8 is a `prev/next_image_id` bug in `utils/conversion.py`, which we don't use;
- #7 confirms the leaderboard trackers are third-party SOTA fine-tuned with default hyperparameters.

**Remediation** (`scripts/labels.py`; the dataset itself is untouched):
- `LABEL_OVERRIDES = {VID30: Training/VID31/VID31.json}`
- `EXCLUDED = {VID31}`
- VID30.json is never read.

Both `build_yolo.py` and `convert_gt.py` route through it.

**Consequences:**
- **Test split: unaffected.** All test-split results and paper comparisons stand.
- Old val: 1364 of 4106 boxes (33%) were VID17's boxes on VID30's images. Every val metric before
  2026-10-01 is void. That includes the Run 1/2 "recall ceiling" diagnosis and the "val is unrepresentative" conclusion.
- Runs 1–2 trained on ~2.7k VID31 frames with VID30's boxes.
- The corrected val split is usable again for model selection.

### 1.8 SurgiTrack as specified by the paper (read 2026-10-14)

Source: Nwoye & Padoy, *Medical Image Analysis* 101 (2025) 103438, local copy `surgitrack_repo/surgi_track.pdf`
(14 pp). Section/equation numbers below refer to it.

**Pipeline (Fig. 3).** YOLOv7 detector → Siamese direction estimator on tool crops → Harmonizing Bipartite
Graph Matching (HBGM) → multi-perspective tracklets → offline tracklet interpolation over the whole sequence.

| Component | Specified | Not specified (we must choose) |
|---|---|---|
| Detector (§4.2) | YOLOv7 pretrained on CrowdHuman + MOT20, fine-tuned; **NMS 0.3**; AP50 80.6 / AP50:95 56.1 | Input listed as "542 × 655" (odd); conf threshold |
| Preprocessing (§4.3.1) | "Slicing & padding": crop each box with a % of surrounding pixels so the **shaft** (which points to the trocar) is visible; zero-pad at frame borders; GT boxes for training, predicted for test | The padding % |
| Direction estimator (§4.3.2) | EfficientNet-B0, 224×224 input; attention A = softmax(KQᵀ/√d)V, framed as P(θ\|B) (Q = direction vectors, K = box features, V = direction priors) | Q/K/V dimensions, direction-feature size |
| Operator head (§4.3.3) | Linear on [A, C] (direction features ⊕ tool class) → softmax over 4 operators (null, MSLH, ASRH, MSRH) | How C is encoded |
| FSL (§4.3.4) | Weighted cross-entropy on operator labels (Eq. 5 written as BCE with sigmoid) | Class weights |
| WSL | Siamese contrastive; different track IDs ⇒ different operators (negative pairs) | Pair sampling |
| SSL | Contrastive, margin m = 0.5 (Eq. 6). Multi-tool frame: tools are negatives of each other. Positives: soft augmentation (scale, perspective, rotation < 10°, mixed). Single-tool frame: negatives by rotating 80–100° or 170–190° | Augmentation magnitudes |
| Training (Table 2) | Adam, lr 3e-4, wd 1e-5, batch 32, 132 epochs, plateau LR decay; 123M params total; 4×V100, 48 h | — |
| Matching cost (§4.4.1, Eq. 7–10) | α·(1−IoU) + β·(1−cos(θᵢ,θⱼ)) + γ·Dist_class, with Dist_class = 1−S (same class, S = class prob.) or τ (different class, above match threshold). Bipartite matching (Hungarian). Optional 2nd association on low-score boxes (BYTE) | α, β, γ, τ, match threshold |
| Track states (§4.4) | New, Active, **Lost (5 s = 125 frames, reactivatable in all perspectives)**, OOCV (lost > 5 s: ends visibility track; reactivatable for intraop/intracorp), OOB (ends intracorporeal; reactivatable only for intraop), Removed | Removal criteria for spurious "New" tracks |
| Harmonization (§4.4.2) | (A) Class-direction check, Eq. 11: θᵢᵗ = θⱼᵗ⁻¹ and Cᵢᵗ ≠ Cⱼᵗ⁻¹ ⇒ track j becomes OOB (a new tool came through the same trocar). (B) Hierarchy: new ID in intraop (p=3) ⇒ new IDs in p=2 and p=1; Lost in p=1 ⇒ Lost in p=2,3; OOCV in p=2 ⇒ OOCV in p=3. (C) Referential integrity: a state change in one perspective is reflected in all | What "θ equal" means (a threshold; §5.2 uses 0.5 for embedding consistency) |
| Recovery (§4.4.3) | Unmatched detection vs inactive tracks: S = α·Dist_direction + β·𝟙(C≠C); take the lowest if < τ_rec, else new track | τ_rec |
| Versatility (§4.4.4) | KF, appearance, CMC, similarity can be added as extra weighted cost terms | — |
| KB baseline (§4.5) | Inter-class switch constraint + max-instance constraint (new track only if the class is under its max instance count, else lower the threshold until matched); intraop only | Per-class max counts |

**Targets (Table 6, test, 25 fps, class-agnostic):**

| HOTA (DetA / AssA) | Intraoperative | Intracorporeal | Visibility | #IDs intraop (GT 70) |
|---|---|---|---|---|
| SurgiTrack FSL | **67.3** (70.8 / 64.1) | **55.2** (70.8 / 43.2) | 61.6 (70.9 / 53.9) | **72** |
| SurgiTrack WSL | 56.5 | 34.6 | 58.4 | 79 |
| SurgiTrack SSL | 60.2 | 39.4 | **62.8** (71.7 / 55.3) | 85 |
| KB baselines (ByteTrack / Bot-SORT / SMILE) | 36.5 / 37.4 / 37.5 | — | — | 427 / 315 / 266 |

One SurgiTrack run produces all three ID sets (identical #Dets across perspectives, e.g. FSL 27499).
FSL's 72 intraop IDs vs 70 GT means it enforces almost exactly one ID per physical tool instance.

**Ambiguities to resolve by experiment, not by guessing:**
1. Which feature set gives the headline 67.3. The ablations (Table 4: best 62.6 = AF + DF; Table 5: HBGM + weighted average-and-vote = 61.5) are lower and
   appear to use SSL.
2. The FSL loss is written as BCE with a sigmoid while the head is softmax. Treat as multi-class cross-entropy.
3. Offline tracklet interpolation (Fig. 3c) is part of the pipeline. Must be included for a like-for-like comparison and disclosed.
4. Direction estimator quality is reported separately (Table 3: FSL operator mAP 81.2; SSL embedding consistency ≥ 88%).
   That is a component-level checkpoint we can verify before any tracking.

Practical consequence: the dataset ships `operator` labels on every box (§1.6), so **FSL is the lowest-risk first target**.

**Addendum (2026-10-26) — what the paper says about tuning at 25 fps, and mechanisms not yet implemented:**
- The paper never states how the tracking hyperparameters (α, β, γ, τ, τ_rec) were chosen, nor which split its ablations used.
  §5.1: "official splits ... 10, 2, and 8 videos for training, validation, and testing"; Table 2 holds training settings only;
  §3: "Raw videos, recorded at 25 FPS, are provided for inference". Yet Tables 4–5 are "@ 25 FPS". With only test public at
  25 fps, either test was used or the authors (dataset creators) had internal 25 fps train/val video. **Our protocol (§2.9) is
  stricter than anything the paper documents**; say so in any write-up.
- ID inflation is not reported. FSL gets 72 intraop IDs (GT 70). The only fragmentation mentioned is at the start of a video
  ("stabilizes in few seconds"). The stated limitation is a same-class tool swapped through the same trocar.
- **Cost ensemble (Table 5, intraop @ 25 fps, with HBGM): Min 29.3 · Avg 37.4 · w.Avg 36.7 · Vote 56.4 · w.Vote 58.0 ·
  w.A.V 61.5 HOTA.** Our `hbgm.py` uses a weighted average (≈ w.Avg). Voting is worth ~+20–25 HOTA in their ablation, which makes it the
  largest unimplemented mechanism. How a "vote" works is not specified.
- §4.4.2 C: "persistent trajectory patterns in p = 3 is relied on to dynamically adjust thresholds for the inactive tracks". Unspecified.
- §4.5 KB max-instance: over capacity, "the matching threshold is incrementally lowered until the candidate tool is matched to
  a probable existing trajectory". That is forced matching, where our bank creates overflow slots.

---

## 2. Decisions

### 2.1 Build the evaluation harness before anything else
Because no reference implementation exists (§1.1), the only way to know whether a component is
correct is to measure it against the paper. The harness needs neither GPU nor frames, so it was
also the one thing unblocked while the GPU driver was broken.

### 2.2 Class-agnostic tracking — **resolved 2026-10-14: class-agnostic is correct**
All 7 tools are tracked and scored as a single class. The paper's main results (Table 6, = README leaderboard) are
class-agnostic. Evidence from the paper (`surgitrack_repo/surgi_track.pdf`, Table 7, intraoperative):

| | overall HOTA (Table 6/7) | mean of the 7 class-wise HOTAs |
|---|---|---|
| ByteTrack | 15.8 | 14.2 |
| Bot-SORT | 17.4 | 15.2 |
| SMILEtrack | 15.9 | 14.4 |
| SurgiTrack (SSL) | **60.2** | **42.2** |

The overall score is not the class mean. It also exceeds every class-wise score except hook's, which per-class
scoring cannot produce (per-class scoring adds class-confusion errors). A box-weighted average is ruled out too:
grasper + hook are 80% of boxes and would pull the baselines to ~12–13. Table 7's class-wise HOTA is a supplementary
breakdown, intraoperative only.

Consistent with this, our class-agnostic baselines reproduce Table 6 within ~1 HOTA (§6). Counter-signal noted for completeness:
the official TrackEval CTK20 class defaults to per-class (`CLASSES_TO_EVAL` = 7 classes, `COMBINE_CLASSES=False`,
with `-1: combine` available). The published numbers evidently used the combined mode. `convert_gt.py --per-class` remains
available if a class-wise table (Table 7 analogue) is wanted.

### 2.3 Ultralytics YOLO11 instead of YOLOv7
Deliberate deviation from the paper. Justified by §1.4: detection is a commodity here, every method
sits at DetA ~70, and the research lever is association. YOLOv7's 2022 codebase would have cost
significant time fighting pinned dependencies for no expected metric gain. To disclose in any
write-up; a YOLOv7 run can be added later for a like-for-like fidelity claim.

### 2.4 Decode test mp4s on the fly rather than extracting frames
Extracting all ~505k test frames would cost ~30GB for no benefit, and would tempt writing into the
dataset folder. Detection will stream from the mp4s instead.

### 2.5 Detect once, cache, then run many trackers
The expensive step is the detector pass over ~505k frames. ByteTrack, Bot-SORT and eventually
SurgiTrack are all just different association logic over the *same* detections. Caching detections
to disk means the costly pass happens once and every subsequent tracker experiment is cheap.

### 2.6 Training configuration
- **640px, batch 16.** First attempt at 832px OOM'd at batch=16, again at batch=8, and silently fell
  back to **batch=4** — which would have been slow and degraded batchnorm statistics. Killed and
  restarted. At 640px the GPU sits at 97% utilization / 8.7GB of 12.3GB. Tools are large in frame and
  native width is only 854, so the resolution cost is small.
- **Augmentation:** `flipud=0.0` (no vertical flip — surgical views have a consistent gravity//camera
  orientation), `fliplr=0.5`, `degrees=10`, `scale=0.5`, mosaic on with `close_mosaic=10`.
- **60 epochs, patience 15**, seed 0.
- Images are **symlinked** into the YOLO tree, not copied — keeps the dataset read-only and avoids
  duplicating ~20GB.

### 2.7 Dataset is strictly read-only
All derived artifacts go to `work/`. Nothing is ever written into `data >`.

### 2.8 Remap misfiled labels in code; exclude VID31; keep the official split (2026-10-01)
- VID30 stays in **val** (official split), now with its true labels (VID31.json). Training drops to
  9 videos. That is 16% fewer training boxes than the paper had, which may cost a little detector quality. It does
  not affect test-split comparability.
- VID31's frames are **not** pseudo-labelled for GT. They could serve later as weak supervision for
  training only, never for evaluation.
- Old derived data is kept (`yolo/`) so Runs 1–2 stay reproducible. Corrected data goes to new dirs
  (`yolo_remap/`, `yolo_remap_neg/`).
- Revisit if upstream ships corrected labels: re-run `verify_dataset.py` after any re-download.

### 2.9 Tuning protocol for SurgiTrack's unspecified hyperparameters — pre-registered 2026-10-15, before any HBGM result
The paper leaves α, β, γ, τ, τ_rec, the "same direction" threshold, etc. unspecified (§1.8). Only the test split has 25 fps
video; train/val ship 1 fps frames. Four runs will be reported together; **which one is the headline is fixed now, before results:**

| Run | How hyperparameters are chosen | Role |
|---|---|---|
| **A — headline** | Tuned on **Validation at 1 fps** (VID110 + VID30, corrected labels), then applied unchanged to test at 25 fps | **The number we report and compare with the paper** |
| B | No tuning: fixed values from the paper and common defaults | Shows how much tuning matters |
| C | Leave-one-video-out on the 8 test videos (tune on 7, score the 8th) | Transfer across surgeries |
| D | Tuned directly on all of test | **Optimistic upper bound only**; never reported as the result |

Rule: we do **not** pick the protocol by its test score. That would be tuning on test. If A and D are close, the method is
robust to its settings. If A is far below D, the 1 fps → 25 fps transfer is the problem to investigate.
Implementation note: C and D come from one grid of test runs (each config run once on all 8 videos, per-video results
kept, folds selected afterwards). Dataset snapshot taken before these runs: `snapshots/dataset_before_hbgm_runs.tsv`.

**Search space and objective, fixed 2026-10-15 before any grid result** (only run B had been seen, test HOTA 40.4 / 39.9 / 55.1;
val 63.6 / 57.6 / 62.3):
- Objective: **mean HOTA over the three perspectives** (one config yields all three ID sets). Ties go to the first config in grid order.
- Grid (486 configs, identical for A, C, D): `w_dir` ∈ {0.25, 0.5, 0.75}; `match_thresh` ∈ {0.6, 0.8, 0.9};
  `rec_thresh` ∈ {0.25, 0.5, 1.0}; `same_dir` ∈ {0.1, 0.25, 0.5}; `new_thresh` ∈ {0.5, 0.6, 0.7}; `interp_sec` ∈ {0.8, 5}.
- Fixed: `lost_sec` = 5 (specified by the paper), `t_high` 0.5, `t_low` 0.1, `ema` 0.9, `w_conf` 0, second association on.
- B = `hbgm.DEFAULTS` (w_dir 0.5, match 0.8, rec 0.25, same_dir 0.25, new 0.6, interp 0.8). It is inside the grid.
- A: argmax over the grid on val (1 fps) → that config's test score. C: for each test video, argmax over the grid on the
  other 7 (TrackEval-combined) → score on the held-out video; the 8 held-out results are combined. D: argmax on all of test.

**Second round, pre-registered 2026-10-25 before any grid result (TRK09):** HBGM + intraoperative identity bank
(`--bank`: capacity from training labels [3,1,1,1,1,1,1], overflow migration, Lost-holder merge; TRK08 notes). Same 486-config grid,
same objective, same protocols A–D and the same rule: **A is the headline**. The bank adds no tunable parameter (the slot-reuse threshold
is `rec_thresh`). Disclosure: the bank's mechanism fixes were found by diagnosing test outputs (ANA02); val improved at every step.

### 2.10 No test-set leakage — user rule (2026-10-26), and an audit of past steps
**Rule (user):** "I don't want any data leakage from the test set." Test labels or scores may never inform design, tuning,
selection or diagnostics. No test dev/holdout split, no exploratory test shots. Selection uses val (or train), preferably
**val tracking HOTA**. Test is scored once per val-fixed candidate. Questions answerable only with 25 fps test data are out of
scope unless 25 fps train/val source video becomes available.

**Audit of steps behind the TRK09-A headline that used test:**
1. Detector choice DET04 over DET05 was made on the 8-video test comparison (§6, 2026-10-02). → Re-select by val tracking HOTA.
2. DIR03 was not carried forward because of its test feature metrics (step 9). → Re-select DIR01–04 by val tracking HOTA.
3. The identity bank's overflow-migration and Lost-holder merge were found from test diagnostics (ANA02, after ANA01). The bank's
   capacity rule itself comes from train/val labels. Val improved at every step (61.15 → 61.53 → 61.68 → 61.97), so val alone
   accepts them, but the ideas were test-inspired. **Disclosed.**
4. The OOB filter rule is label-free (a static anonymization screen with ~70 phantom boxes per frame), but its adoption was checked against
   test AP, and its template was cut from a test video's pixels (no labels). **Disclosed.**
5. Grid ranges (§2.9) were fixed after seeing run B's test score. **Disclosed.**
6. Protocols C/D tune on test. They were reported only as analyses, never used to choose. **No new ones will be computed.**
7. **Lapse (2026-11-03, ANA04):** a per-video breakdown of the already-scored TRK13 / TRK15 / TRK16 test results was computed and
   cited as evidence that steps 16–17 generalize. It changed no config, but it is a test diagnostic. It is **withdrawn**:
   ANA04's conclusions rest on val only.

**Tightened protocol (user, 2026-11-03):** "use the test set for testing purpose only, do not use it to gain performance on
these test set". From step 18 on:
- No test run after each development step. Components are developed and accepted on val (and train cross-validation) only.
  Test is scored once, at the end of a development cycle, only when the user asks for a final evaluation.
- No test breakdowns of any kind (per video, per class, error analyses, "report-only" tables), and test numbers are never cited as
  evidence for a design.
- Already disclosed: TRK13, TRK15 and TRK16 each scored test once, in sequence, as val-fixed candidates.
Baseline reproductions (ByteTrack/BoT-SORT) use their repos' defaults. The "no aspect-ratio filter" choice also holds on train GT.

---

## 3. Environment

| Component | Value | Note |
|---|---|---|
| GPU | RTX 4070, 12GB, driver 610.57.04 | Was initially unusable — kernel module 610.43.02 vs userspace 610.57.04 after a package upgrade without reboot. Fixed by rebooting. |
| Python | conda env `surgitrack`, 3.11 | The project `.venv` is Python **3.14** and holds only the Synapse downloader — unusable for PyTorch. |
| torch | 2.11.0+cu128 | sm_89 verified |
| ultralytics | 8.4.163 | |
| TrackEval | patched clone | see §1.3 |
| ffmpeg | system: not installed, **not needed** | `opencv-python` bundles its own decoder, avoiding a sudo install. OpenCV can only *write* `mp4v`, so `imageio-ffmpeg` (bundled static ffmpeg 7.0.2) was pip-installed for H.264 output (2026-10-01). |
| `gh` CLI | not installed | Read GitHub issues via `curl https://api.github.com/repos/...` |
| scikit-learn | 1.9.1 | pip-installed 2026-10-14 (position baseline, AP metrics) |
| pretrained weights | `external/pretrained/` | yolo11m.pt, **yolo11l.pt** (DET07), yolo26n.pt (Ultralytics AMP check) |
| pinned packages | `requirements.txt` | full `surgitrack` env (torch 2.11.0+cu128 via the PyTorch cu128 index); `requirements-download.txt` = Synapse-only `.venv` |

---

## 4. Status

*As of 2026-11-23.*

**Results (test, class-agnostic HOTA: intraoperative / intracorporeal / visibility):**

| | HOTA | notes |
|---|---|---|
| Paper SurgiTrack FSL / SSL | 67.3 / 55.2 / 61.6 · 60.2 / 39.4 / 62.8 | Table 6 |
| **Ours — headline TRK22 (no leakage)** | **60.2 / 54.7 / 60.3** | TRK16 + RI keyframes (step 20) + step 21 tracker fixes + `lost_sec` 7 s and NMS 0.3 (step 24), all selected on val; test once (step 26). Intraop IDs 72 (GT 70) |
| Ours — TRK16 (no leakage) | 58.5 / 48.8 / 61.0 | TRK15 + S4 operator-keyed grasper identity (margin 0.2, per visibility track); selected on val, test once (step 17) |
| Ours — TRK15 (no leakage) | 57.0 / 49.0 / 61.0 | TRK13 + offline tracklet stitching (S1 visibility gaps ≤ 3 s, S2 intracorp re-join ≤ 30 s); selected on val, test once (step 16) |
| Ours — TRK13 (no leakage) | 57.1 / 46.0 / 59.6 | DET07 + DIR02 + HBGM with bank; selected on val, test once (step 14) |
| Ours — same model, tracker at 5 fps / 1 fps (TRK14) | 59.3 / 49.5 / 60.2 · 58.4 / 50.8 / 60.1 | analysis only; does not change the headline (step 15) |
| Ours — TRK09-A (superseded) | 55.8 / 46.2 / 58.7 | relied on test-informed choices (§2.10) |
| Our ByteTrack / Bot-SORT (paper) | 17.3 / 27.9 / 45.0 (15.8 / 24.7 / 41.5) · 16.5 / 26.2 / 43.4 (17.4 / 27.0 / 44.7) | baselines reproduced |

**Done:**
- Dataset verified against the official repo; misfiled VID30/VID31 labels found and remapped (§1.7, §2.8); test GT matches the paper exactly (§1.2).
- Evaluation harness validated at 100 (§1.3); class-agnostic scoring confirmed from the paper (§2.2); 25 fps tracking / 1 fps scoring protocol (§1.5).
- Detectors DET01–07; detections cached at 25 fps; "Out of Body" anonymization screen found and filtered (§6).
- Official ByteTrack and Bot-SORT reproduced (§6).
- SurgiTrack reimplemented (§1.8): direction estimator (DIR01–04; Table 3 MSLH/ASRH and consistency match the paper, grasper MSRH does not), HBGM
  tracker, identity bank (max-instance constraint from training labels), pre-registered tuning protocol (§2.9).
- Negative results, kept: bank-guided birth (TRK10), cost voting (TRK12, val cannot discriminate), DIR02–04 variants (step 9), RFS detector (TRK11).
- No-leakage rule adopted (§2.10); past test-informed steps audited; clean scripted re-selection → headline TRK13 (step 14).
- Frame-rate study (TRK14): the tracker scores higher at 1 / 5 fps than at 25 fps (step 15).
- Class consensus and offline tracklet stitching (TRK15, step 16): stitching adopted (+3.0 intracorp, +1.4 visibility on test);
  class consensus and the intraop capacity merge (S3) not selected on val.
- Operator-keyed grasper identity (TRK16, step 17): grasper intraop ID = consensus operator; +1.5 intraop on test.
- Detection without retraining (TRK17, step 18, val only): TTA and WBF ensembles all below DET07 on val. Negative, kept.
- Detector at 832 px (DET09 / TRK18, step 19, val only): val tracking 63.56 vs DET07 66.83. Negative, kept.
- Frame-rate-invariant HBGM (TRK19, step 20, val only): identity decisions on a 1 s keyframe schedule + per-second EMA (`kf_sec`, `ema_sec`).
  Exact no-op at 1 fps; identical result on val×25 (frames repeated), where the old tracker loses 4.2. Adopted for the next final
  evaluation on the design argument; its real 25 fps effect is unmeasured (no 25 fps non-test video).
- Workspace reorganised with experiment IDs (`README.md`, `EXPERIMENTS.md`); `requirements.txt` exported.

**Open problems:**
1. **Identity at 25 fps:** intraop IDs 100 vs 70 GT at 25 fps, but 74 at 1 fps (TRK13 model). HBGM is not frame-rate invariant, and every
   hyperparameter was tuned on 1 fps val. Val cannot show 25 fps behaviour, and test may not be used (§2.10).
   Stitching fixed much of the intracorp over-split (715 → 446 IDs, GT 247) but not intraop (98 → 99).
   Step 20 (TRK19) makes HBGM's identity decisions rate-invariant by design (keyframes + per-second EMA); verified on val at 1 fps and on
   val×25 only. Whether it closes the 25 fps gap is unknown until the final evaluation or 25 fps non-test video.
2. **Grasper ↔ grasper switches:** partly fixed offline by S4 (val wrong-ID grasper boxes 5.2% → 3.0%). The online tracker
   still ignores `op_prob`, and the S4 segment split costs 0.2 intracorp on test (IDs 446 → 579).
3. Grasper MSRH direction (test AP 23–29 vs val 64–66 for every estimator variant): likely a train/val → test shift.
4. Detection: DetA ~68 vs the paper's ~71.
5. Paper details never specified: the vote in Table 5, "dynamically adjusted thresholds" (§4.4.2 C), all tracker hyperparameters, and which
   split the 25 fps ablations used (§1.8 addendum).

**In progress:** EXPERIMENT_PLAN v2 (`writing/EXPERIMENT_PLAN.md`, step 27), a robustness-ablation programme on top of S0 = TRK22. Phase A (association-only): A1 CMC, A2 BYTE thresholds + operator veto, A3 gated embedding update and A5a GSI were all rejected on val (TRK24); A4 is n/a (already in S0); A5b (learned long-gap linker, TRK25) is neutral (+0.13). C2 (memory gallery, TRK26) is neutral (+0.15, all from its operator gate). SA = S0, so the pipeline is unchanged. Phase B (step 30, TRK27): segments 1 and 2 are done (B2, B3 rejected; screens B1a fail, B1b pass, B1c fail, B1d pass); segment 3 (B1e) is next. Pending after it: Phases C–D (B needs GPU runs, launched by the user, and a GPU budget). Step 26: final test of the TRK22 pipeline → **new headline 60.2 / 54.7 / 60.3**. Step 25 (TRK23): image-dependent Q/V (DIR05) rejected on val (64.82 vs 67.01); pipeline unchanged. Step 24 (TRK22): NMS 0.3 adopted, `lost_sec` 7 s selected on val (67.01); new pipeline = `paths.PIPELINE`, not yet scored on test. Step 23 (TRK21): `PAPER_VALIDATION.md` findings verified (NMS 0.3 recommended, +0.15 val; recovery/exchange widening rejected). Step 22 (TRK20) is waiting for a user decision on the step 21 fixes (pulled code 64.30 vs 66.83 on val; all of it from the Lost-window fix B).

**Next (needs a user decision):**
1. Val-measurable follow-ups: the learned tracklet-pair scorer (option #2 of 2026-11-03), operator evidence inside the online
   bank (slot choice), or appearance re-ID features (paper Table 4 AF).
2. Obtain 25 fps source video of the train/val surgeries. This is **not part of CholecTrack20**: the release ships train/val as 1 fps
   frames and test as 25 fps mp4, as the dataset paper describes (§3.1: raw videos from Cholec80 and CholecT50, subsampled 25 → 1 fps).
   The 25 fps raw videos would come from **Cholec80**, a separate CAMMA dataset with its own access request.
   - It likely covers only IDs ≤ 80: train VID02/04/11/13/17/23/37 and val VID30.
   - VID92/96/103/110/111 appear to be CholecT50's non-Cholec80 videos, which are public only at 1 fps.
   - The ID mapping must be verified (CAMMA's `camma_dataset_overlaps` repo, or frame matching).
   - Only train/val IDs may be used; Cholec80 also contains the test surgeries.
   - It unblocks frame-rate-invariant association (e.g. identity decisions on a 1 fps keyframe schedule with 25 fps
     continuity) without test leakage.
3. Otherwise treat TRK16 as the final reproduction number. Optional reporting extras: baselines at 1 / 5 fps (paper Fig. 4),
   class-wise table (Table 7), WSL/SSL variants.
4. Optional: comment on upstream issue #10 with the VID30.json = VID17 finding (public, needs user sign-off).

## 5. Scripts

All in `scripts/`; locations come from `scripts/paths.py`. Folder and experiment naming: `README.md`.

| Script | Purpose |
|---|---|
| `paths.py` | **Single source of truth for all locations**, and the live pipeline (DET07 / DIR02 / CACHE09, 12, 13 since TRK13) |
| `labels.py` | **Which label JSON belongs to which video** (VID30 frames ← VID31.json; VID31 excluded) |
| `kb.py` | Training-label knowledge: `intraop_capacity()` = max intraop IDs per class per training video ([3,1,1,1,1,1,1]) |
| `verify_dataset.py` · `render_vid30_remap.py` · `dataset_snapshot.py` | Dataset check vs official repo · remap check video · size + mtime snapshot/compare (dataset unchanged) |
| `convert_gt.py` · `make_perfect.py` · `run_eval.py` | JSON → MOT GT per perspective · GT-as-prediction (harness = 100) · TrackEval HOTA/CLEAR/Identity (`--trackers TRKnn_…`) |
| `track_on_gt.py` | SORT on GT boxes (association ceiling, §1.4) |
| `build_yolo.py` · `train_det.py` · `eval_det_test.py` | YOLO datasets (YDn) · detector training (`--name DETnn_…`; Ultralytics' OOM batch-halving disabled) · test AP from mp4 frames |
| `cache_dets.py` · `find_oob.py` · `dets.py` | Detector on every test frame → `CACHEnn_test-dets_…` · OOB screen segments (template match) · `load_dets(cache, vid, drop_oob=True)` |
| `cache_gmc.py` · `run_tracker.py` | Bot-SORT camera-motion warps (official GMC) · official ByteTrack / Bot-SORT on cached detections (`--exp TRKnn_…`) |
| `crops.py` · `direction_model.py` · `train_direction.py` · `eval_direction_test.py` | Padded crops + box geometry · direction estimator · training (`--balance`, `--geom`; stops on OOM) · Table 3 analogue on test |
| `cache_dirfeat.py` · `cache_val.py` | Direction features for every OOB-filtered test detection · val (1 fps) detections + features (`--det --est --out --imgsz`; step 18: `--augment` TTA, `--fuse` WBF of existing val caches) |
| `hbgm.py` | HBGM tracker (§1.8 / steps 4–13): cost, BYTE pass, states, Eq. 11, recovery, hierarchical IDs, interpolation; options `iop_bank`, `birth_conf`, `ensemble`, `cls_pen` (class consensus, step 16), `kf_sec` / `ema_sec` (frame-rate invariance, step 20) |
| `run_hbgm.py` | Run HBGM on test/val, write MOT for 3 perspectives, evaluate. `--exp --name --bank --set k=v`, cache overrides, `--stride {1,5,25}` (test frame rate), `--repeat R` (val only: every frame repeated R times at R fps, step 20 check) |
| `grid_hbgm.py` · `analyze_grid.py` · `protocol_a.py` | Pre-registered 486-config grid (§2.9; `--fixed k=v` holds extra settings fixed) · protocols A–D · protocol A only (val-best → test once; `--val-from`) |
| `report_step25.py` | Step 25: gate, rule and report (operator mAP, feature spectra) after the DIR02 / DIR05 val grids → `TRK23…/summary.json` |
| `select_lost_sec.py` | Step 24: `lost_sec` grid on val for the pipeline with the step 21 fixes and NMS 0.3 → `TRK22…/selection.json` (`pipeline_params`) |
| `verify_findings.py` | Step 23: remaining `PAPER_VALIDATION.md` findings on val (feature spectrum, `rec_lost`, `eq11_all`, NMS 0.3 cache) on two bases → `TRK21…/summary.json` |
| `verify_fixes.py` | Step 22: step 21's HBGM fixes A/B/C measured on val, variants built by reverting each fix from the current `hbgm.py` → `TRK20…/summary.json` |
| `test_hbgm_fixes.py` · `validate_paper_modules.py` | Step 21: synthetic unit tests (15) · synthetic paper-module audit (no dataset) |
| `rate_check.py` | Step 20 val checks of the frame-rate-invariant tracker: C1 1 fps regression, C2 val×25, report-only runs → `TRK19…/summary.json` |
| `wbf.py` · `select_candidates.py` | Weighted boxes fusion for detector ensembles (step 18) · val-only pick of the best pipeline candidate (max over its grid) |
| `analyze_errors.py` | Intraop identity error analysis (`--split val|test`, per-class table) |
| `clean_reselect.py` | Scripted no-leakage re-selection (step 14) → TRK13 |
| `stitch.py` | Offline tracklet stitching (step 16): S1 visibility gap closing, S3 intraop capacity merge, S2 intracorp re-join; S4 operator relabel of graspers (step 17); `st_*` options, applied by `run_hbgm.py` before interpolation |
| `grid_stitch.py` | Pre-registered val grids on a fixed base and `--final` (val winner → test once): `--grid step16` (224 configs on TRK13 → TRK15), `--grid step17` (7 configs on TRK15 → TRK16) |
| `retrain_remap.sh` | Historical: Runs 1R / 2R (DET04 / DET05) |

Run scripts kept with their experiments: `experiments/det/run_DET06_DET07.sh`, `experiments/track/TRK11_…/run_pipeline.sh`,
`experiments/track/TRK14_…/run_fps_study.sh`.

| Data (`data_prep/`) | Contents |
|---|---|
| `yolo_datasets/YD1_misfiled-labels` | Pre-remap labels: data behind DET01–03, kept for reproducibility only |
| `yolo_datasets/YD2_remap` | Corrected labels (DET04, DET07) |
| `yolo_datasets/YD3_remap-neg` | YD2 + 114 negatives (DET05) |
| `yolo_datasets/YD4_remap-rfs0.2` | YD2 with repeat-factor sampling (DET06) |
| `gt_mot/` | TrackEval MOT GT; train/val regenerated with the remap, test unchanged |
| `oob/` · `gmc/` · `verification/` | OOB segments + template · Bot-SORT warps · dataset check, remap videos, snapshots |

---

## 6. Experiment log

### Run 1 — YOLO11m @ 640px, batch 16 (2026-09-25)

> **Superseded (2026-10-01):** trained on misfiled labels and measured on a val split with wrong labels for 33% of boxes (§1.7). Kept as history; its val-based conclusions are void. See the corrected re-score and Run 1R below.

Early-stopped at epoch 43 (best epoch 28, patience 15). ~190 s/epoch, GPU 97% / 8.7GB.

**Result: below the paper's detector level.** Val mAP50 = 0.424, mAP50-95 = 0.276, P = 0.583, R = 0.475.

Per class (val, 2461 images / 4106 instances):

| class | instances | P | R | mAP50 |
|---|---|---|---|---|
| grasper | 1887 | 0.603 | 0.542 | 0.434 |
| hook | 1467 | 0.646 | 0.670 | 0.467 |
| specimen-bag | 308 | 0.960 | 0.540 | 0.590 |
| clipper | 116 | 0.715 | 0.655 | 0.639 |
| bipolar | 157 | 0.616 | 0.573 | 0.497 |
| scissors | 56 | 0.488 | 0.321 | 0.306 |
| irrigator | 115 | 0.059 | 0.026 | **0.036** |

**Diagnosis — three hypotheses tested and two rejected:**

1. *Labels are misaligned?* **No.** Rendered converted labels onto frames; boxes wrap tools
   precisely (specimen-bag, grasper jaws, scissors tip, hook). Coordinates are correct. Note that
   matching box *counts* (§1.2) would never have caught a normalization or axis-swap bug — the
   visual check was necessary.
2. *Invisible tools are annotated, teaching the detector to hallucinate?* **No.** `visible` and
   `visibility` are 1 for every object in every split. (`occluded=1` runs 59–92%, but that flag
   evidently means partial occlusion, not absence.)
3. *Class confusion — irrigator collapsing into grasper (15811 vs 663 instances)?* **No.**
   Class-agnostic AP50 = 0.438 vs 7-class 0.424 — essentially identical. Class confusion costs
   almost nothing here, which is fortunate since tracking is class-agnostic anyway.

**Actual cause — a recall ceiling.** At conf=0.001 (accepting every prediction) max achievable
recall is only **0.628**. Breaking down every GT box by best IoU against any prediction:

| best IoU | count | share | median box area |
|---|---|---|---|
| ~0 (nothing detected) | 706 | 17.2% | 1.79% of frame |
| 0.01–0.3 (found, badly localized) | 633 | 15.4% | 3.58% |
| 0.3–0.5 (near miss) | 189 | 4.6% | 1.85% |
| ≥0.5 (matched) | 2578 | 62.8% | 3.13% |

Median best-IoU per class is **0.72–0.84** for grasper/hook/clipper/bipolar/specimen-bag. So
localization quality is good **when the detector fires**; the deficit is ~25% of boxes missed
outright, fairly uniformly across classes (scissors 32%, bipolar only 6%).

**Leading hypothesis: input resolution.** Median box area is 0.60% of frame for irrigator and 1.75%
for hook — roughly 45px and 77px at 854x480, shrinking to ~34px and ~58px once letterboxed to 640.
Irrigator is both the smallest and the worst-performing class, which fits.

**Gap to target:** a 62.8% match ceiling caps DetA near 63 against the paper's 70.8 — meaningfully
short, but the same order. Worth one improvement run, not an open-ended hunt, because §1.4 showed
detection is worth only a few HOTA points while the association gap is ~50.

### Run 2 — YOLO11m @ 832px, batch 8, + negatives (2026-09-25)

> **Superseded (2026-10-01):** trained on misfiled labels and measured on a val split with wrong labels for 33% of boxes (§1.7). Kept as history; its val-based conclusions are void. See the corrected re-score and Run 2R below.

Launched to test the resolution hypothesis. Config differences from Run 1:

| | Run 1 | Run 2 |
|---|---|---|
| imgsz | 640 | **832** |
| batch | 16 | **8** |
| train images | 16929 | **18248** (+1319 tool-free negatives) |
| val images | 2461 | 2461 (unchanged, deliberately) |
| patience / epochs | 15 / 60 | **25 / 80** |

Memory prediction held: 832px scales ~1.69x per image but batch 8 halves it, so ~0.85x of Run 1's
8.7GB. Measured **7.37GB at 95% GPU** — fits comfortably where 832/batch16 OOM'd.

Only **1319** negatives were added, not the ~3288 counted in §1.6 — because negatives were
restricted to the train split (see below), and most tool-free frames live in VID30, which is *val*.

**Process note — a near-miss worth recording.** The first rebuild added 1972 negatives to **val**
as well. That would have silently changed the validation set between runs, making Run 2's mAP
incomparable to Run 1's and inviting a false conclusion about whether resolution helped. Caught
before launch; `build_yolo.py` now hard-codes negatives to train only and val was rebuilt to be
byte-identical (2461 images / 4106 boxes / 0 empty labels, verified). **Rule going forward: when
changing training data to test a hypothesis, the eval set must not move.**

**Result: the resolution hypothesis is REJECTED.** Stopped at epoch 45 (best epoch 20).

| metric (val) | Run 1 @640 | Run 2 @832+neg |
|---|---|---|
| mAP50 | 0.4235 | 0.4394 |
| mAP50-95 | 0.2757 | 0.2762 |
| precision | 0.5827 | **0.6006** |
| recall | 0.4753 | 0.4746 |
| class-agnostic AP50 | 0.4381 | **0.4833** |
| **ceiling recall** | **0.6276** | **0.6266** |
| matched >=0.5 | 62.8% | 62.7% |

Per-class miss rate (IoU<0.1) is unchanged to the point: grasper 28%→28%, hook 24%→24%,
irrigator 28%→28%, clipper 25%→25%, specimen-bag 12%→12%.

Higher resolution plus negatives bought **precision** (0.583→0.601) and class-agnostic AP
(0.438→0.483) — the negatives did suppress false positives as intended — but recovered
**not a single missed box**. Small object size is therefore not the cause of the recall ceiling.
Both runs are stuck at exactly the same ~62.7% of GT boxes being findable at all.

**Methodological flaw found in my own diagnosis.** All of the above is measured on **val**
(VID30 + VID110, 2 videos), but the paper reports DetA on **test** (8 videos). Comparing our val
number against their test number was never valid. Val is also small and may be unrepresentative —
VID30 in particular is the video with 318 missing frames and 1,969 tool-free frames.

Before drawing any further conclusion about detector quality, the detector must be evaluated on the
**test** split — decoding the annotated frames from the test mp4s (`scripts/eval_det_test.py`,
which also handles the VID111/VID92 1920x1080 resize). That run is what should be compared to
DetA 70.8.

**Lesson:** always evaluate on the same split the target number was reported on, before concluding
a gap exists. Two training runs were spent optimizing against the wrong reference.

### Test-split detector evaluation (2026-09-26) — the "detector gap" was an artifact

> **Partly superseded (2026-10-01):** the test numbers stand. The *explanation* ("val is unrepresentative") was wrong: val was mislabelled (§1.7). Implications 1 and 3 below are reversed: val is usable again, and Run 1 beats Run 2 on corrected val.

Ran the Run 2 weights over the **test** split's annotated frames, decoded from the mp4s
(`scripts/eval_det_test.py`).

| | val (VID30+VID110) | **test (8 videos)** |
|---|---|---|
| class-agnostic AP50 | 0.4833 | **0.8848** |
| ceiling recall | 0.6266 | **0.9384** |
| matched >=0.5 | 62.7% | **93.9%** |
| best-F1 operating point | P 0.601 / R 0.475 | **P 0.9092 / R 0.8402** @conf 0.283 |

Per-class miss rate (IoU<0.1) on test: grasper **2%**, bipolar 2%, hook **0%**, scissors **0%**,
clipper 1%, irrigator 11%, specimen-bag 9% — against 24–32% on val.

**Conclusion: there was no detector gap.** The detector is strong and comfortably able to support
DetA at the paper's level. The entire "recall ceiling" investigation (Runs 1 and 2, the resolution
hypothesis, the class-confusion hypothesis) was chasing an artifact of a 2-video validation split
that is not representative of the dataset.

**Secondary result — video decoding validated.** The evaluation recovered exactly **29994** GT boxes
from the mp4s, matching the canary (§1.2). This independently confirms that mp4 decoding and
frame-index alignment are correct end to end — the same machinery the 25fps tracking pass depends on.

**Implications:**
1. **Model selection ran on a bad signal.** Early stopping and `best.pt` selection were both driven
   by val mAP. Run 2's "best" was epoch 20 of 45 by a metric that does not reflect test behaviour.
   Later runs should select on something representative — ideally hold out a video from Training
   rather than relying on VID30/VID110.
2. Do **not** tune the detector further. It is not the bottleneck (§1.4), and it is now measured as
   strong on the split that matters.
3. Run 2's weights (`runs/yolo11m_832neg/weights/best.pt`) are the detector going forward — the
   negatives improved precision (0.583→0.601 on val) which matters for tracking, where false
   positives create spurious tracks.

**Lesson (reinforcing the one above):** a small validation split can be actively misleading, not
merely noisy. Two runs and a full diagnostic chain were spent on a gap that did not exist. Measure
on the target split *first*, then optimize.

### Correction: the Validation split was mislabelled, not "unrepresentative" (2026-10-01)

**This revises the conclusion of the 2026-09-26 entry above.** The 0.483 val vs 0.885 test AP50 gap was
caused by **misfiled ground-truth JSONs**, not by VID30/VID110 being atypical videos. It is a known upstream
problem: CAMMA-public/cholectrack20#10, open, maintainer says "ignore VID30 for now".

- `Validation/VID30/VID30.json` = VID17's boxes, classes, operators and all 3 track ids (all 1863 records).
  Only per-frame phase and condition flags differ. VID30 was being scored against another video's boxes.
- `Training/VID31/VID31.json` = **VID30's** labels: 2717 keys == VID30's 2717 PNGs. Runs 1–2 therefore
  trained on VID31's images with VID30's boxes (~2.7k frames of wrong supervision).
- VID31's real labels are not shipped.

Evidence: exact record diff, box overlays (`verify_dataset.py`), and a manual check of the full
side-by-side video `remap_check/VID30_remap_check_5fps.mp4` by the user, who judged the remap accurate.

**Fix (in `work/` only, dataset untouched):** `scripts/labels.py` is now the single source of truth.
VID30's frames use VID31.json, and VID31 is excluded. `build_yolo.py` and `convert_gt.py` both use it.

| | Before | After remap |
|---|---|---|
| Train | 10 vids, 30648 boxes (4836 wrong) | **9 vids, 25811 boxes** · ids 78/192/749 |
| Val | 4605 boxes (1863 wrong), 318 frames w/o PNG | **7578 boxes, 0 missing frames** · ids 18/50/211 |
| Test | 29994 · 70/247/916 | unchanged (canary holds) |

New YOLO dataset: `yolo_remap/` (`yolo/` is kept as the data behind runs 1–2). TrackEval GT train/val in
`gt/` were regenerated; test GT is byte-for-byte the same logic and counts.

**Implications:** runs 1–2 trained on corrupted labels and selected checkpoints on a corrupted val
signal. The test-split result (AP50 0.885) still stands as measured, but a retrain on `yolo_remap/` is
expected to do at least as well. The earlier advice "prefer holding out a training video for model
selection" is no longer needed: the fixed val split is usable.

#### Runs 1–2 re-scored on the corrected val (2026-10-01)

Same `best.pt` weights, 7-class val metrics, old (`yolo/`) vs remapped (`yolo_remap/`) val labels:

| run | val labels | mAP50 | mAP50-95 | P | R |
|---|---|---|---|---|---|
| Run 1 (640) | old | 0.4241 | 0.2757 | 0.5838 | 0.4753 |
| Run 1 (640) | **remapped** | **0.7429** | **0.4318** | **0.7785** | **0.7096** |
| Run 2 (832+neg) | old | 0.4392 | 0.2764 | 0.5879 | 0.4788 |
| Run 2 (832+neg) | remapped | 0.7197 | 0.4046 | 0.7662 | 0.6781 |

The old rows reproduce the logged numbers, so the setup is sound. On the corrected labels:
- the "recall ceiling" disappears;
- **Run 1 beats Run 2** on every metric, which reverses the "Run 2 is the detector going forward" choice. That choice was made on corrupted val.

Every Run 1/Run 2 diagnosis above (recall ceiling, resolution hypothesis, per-class miss rates) was measured against wrong labels for 1364/4106 (33%) of val boxes. Treat those conclusions as void, not as rejected hypotheses.

No leakage: VID30's *pixels* were never in training. Runs 1–2 trained on VID31's pixels with VID30's boxes. Both runs still carry ~2.7k wrongly-labelled training frames, and their best-epoch selection was driven by corrupted val. A retrain on `yolo_remap/` is the clean comparison. The test split (8 videos) should make the final call.

### Runs 1R and 2R — Runs 1–2 retrained on corrected labels (launched 2026-10-01)

Hyperparameters, seed and model are identical to Runs 1 and 2; **only the data changes**. Both are launched
sequentially by `scripts/retrain_remap.sh` (detached). Logs are `train_det_640_remap.log` /
`train_det_832neg_remap.log`; exit codes go to `retrain_remap.status`.

| | Run 1R | Run 2R |
|---|---|---|
| name | `runs/yolo11m_640_remap` | `runs/yolo11m_832neg_remap` |
| data | `yolo_remap/` (no negatives) | `yolo_remap_neg/` (+114 negatives) |
| imgsz / batch / epochs / patience | 640 / 16 / 60 / 15 | 832 / 8 / 80 / 25 |
| train | 14231 imgs / 25811 boxes, 9 videos | same + 114 tool-free frames |
| val | 4430 imgs / 7578 boxes (identical in both) | same |

Caveat: Run 2R's negatives shrink from 1319 to 114. Most of the old "negatives" were unlabelled VID31
frames (which contain tools) or VID30 frames that are now labelled. So 2R vs 1R mostly tests resolution, not negatives.
Compare against the re-scored originals (val mAP50 0.743 / 0.720), then on the test split.

#### Run 1R result (finished 2026-10-01)

Early-stopped at epoch 38; best epoch 23. 1.68 h total, ~158 s/epoch (fewer images than Run 1).

| val (corrected, 4430 imgs / 7578 boxes) | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Run 1 original, re-scored | 0.779 | 0.710 | 0.743 | 0.432 |
| **Run 1R** | **0.783** | **0.776** | **0.789** | **0.450** |

The fixed training labels alone are worth **+4.6 mAP50 / +6.6 recall**, even with one fewer training video.

Per class (Run 1R `best.pt`):

| class | instances | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| grasper | 3299 | 0.899 | 0.881 | 0.920 | 0.635 |
| bipolar | 268 | 0.962 | 0.933 | 0.954 | 0.669 |
| hook | 2516 | 0.946 | 0.950 | 0.961 | 0.567 |
| scissors | 55 | 0.522 | 0.709 | 0.663 | 0.432 |
| clipper | 294 | 0.746 | 0.827 | 0.799 | 0.227 |
| irrigator | 418 | 0.696 | 0.455 | **0.504** | 0.153 |
| specimen-bag | 728 | 0.710 | 0.675 | 0.719 | 0.468 |

The three dominant classes (grasper, hook, bipolar; 80% of boxes) are at 0.92–0.96 mAP50. Weak spots:
- **irrigator** has low recall (0.455).
- **clipper** localizes poorly (mAP50-95 0.227 despite mAP50 0.80).
- **scissors** has only 55 val instances, so its numbers are noisy.

On test, Run 2 had irrigator as its worst class too (11% miss rate), so this weakness looks real, not val-specific.

#### Run 2R result (finished 2026-10-02)

Early-stopped at epoch 59; best epoch 34. 4.42 h total, ~267 s/epoch. Corrected val: P 0.800 / R 0.751 /
mAP50 **0.795** / mAP50-95 **0.459**, essentially tied with Run 1R (0.789 / 0.450). Per class vs 1R:
- better on clipper (0.812) and irrigator (0.530);
- worse on specimen-bag (0.637 vs 0.719).

#### Test-split comparison of all four detectors (2026-10-02) — the deciding measurement

`scripts/eval_det_test.py <weights> <imgsz>`, annotated test frames decoded from the mp4s. GT=29994 in every run,
so the canary holds. Logs are `eval_test.log` (Run 2) and `eval_test_<run>.log`.

| test | class-agnostic AP50 | ceiling recall | best-F1 P / R | irrigator miss | spec-bag miss |
|---|---|---|---|---|---|
| Run 1 (640, misfiled labels) | **0.8989** | 0.9423 | 0.928 / 0.852 | 8% | 4% |
| Run 2 (832+neg, misfiled) | 0.8848 | 0.9384 | 0.909 / 0.840 | 11% | 9% |
| **Run 1R** (640, corrected) | 0.8959 | **0.9445** | 0.922 / 0.849 | **5%** | **3%** |
| Run 2R (832+neg, corrected) | 0.8974 | 0.9380 | 0.919 / **0.864** | 12% | 6% |

**Finding: on test, the four detectors are within 1.4 AP50 points, and the top three within 0.3.**
That is inside single-seed noise. Specifically:
- **The label fix barely moves test.** Wrong boxes on ~2.7k of ~17k training frames (16%) were
  tolerated as label noise. Losing VID31 roughly offsets the cleaner labels. The large *val* gain of
  1R over Run 1 (+4.6 mAP50) comes mostly from val itself being fixed and from checkpoint selection on correct
  val, not from a better detector.
- **Resolution (832 vs 640) does not matter** on test: 0.897 vs 0.896. 640 costs ~40% less per frame.
- Run 2's old "best detector" status came from corrupted val and is now confirmed wrong on test too. It is the weakest of the four.

**Decision: Run 1R (`runs/yolo11m_640_remap/weights/best.pt`) is the detector going forward.** Reasons:
1. It was trained only on verified labels, so it is defensible in a write-up. Run 1 is 0.003 AP50 higher, but on known-bad labels.
2. It has the highest ceiling recall (0.9445) and the fewest misses on the two hardest classes (irrigator 5%, spec-bag 3%). For
   tracking, a missed box is a lost track, while a false positive can be filtered.
3. 640px makes the ~505k-frame detection pass ~40% cheaper than 832.

Consistent with §1.4: detection is now settled and is not worth more tuning. Move on to caching detections and association.

### Detection cache — Run 1R over all test frames at 25 fps (2026-10-02)

`scripts/cache_dets.py runs/yolo11m_640_remap/weights/best.pt 640` → `dets/yolo11m_640_remap/`.
Settings: conf ≥ 0.01 (low-score boxes kept for ByteTrack-style second-stage matching), NMS IoU 0.7,
per-class NMS (raw; any class-agnostic suppression is left to the tracker), fp16. Decoding runs in a
background thread, and VID111/VID92 are resized from 1920x1080 to 854x480.

**Validated on VID12 before launching the rest.** All 29393 frames were decoded (= mp4 frame count).
Annotated-frame AP50 from the cache is 0.8895, vs 0.8892 for an independent fp32 pass, so fp16 and the
decode thread cost nothing. All 827 annotated frames have detections, classes span 0–6, and all boxes are in-frame.

Throughput is ~310 fps, so the whole 505k-frame test set takes ~30–40 min. That makes the cache cheap
to regenerate, which is why decision §2.5 holds comfortably.

**All 8 videos cached (2026-10-02).** 505290 frames, every video decoded to exactly its mp4 frame count, one weights
md5 (`8905744d…`), 18 MB total, ~31 min. VID111/VID92 (1080p decode) ran at ~180 fps, the rest at ~350 fps.

**Finding — the "Out of Body" screen.** VID39 had 2.43M detections (~31/frame vs ~8 elsewhere). The cause:
its last 29766 frames (19.8 min) are the dataset's **anonymization screen**, a fixed pixelated image captioned
"Out of Body" that replaces footage while the camera is outside the patient.
- It is **pixel-identical across all videos** (mean |diff| 0.00; ~0.6 after resizing the 1080p videos).
- `find_oob.py` therefore template-matches every frame. The separation is perfect: OOB frames ≤ 0.22 grey
  levels from the template, every real frame ≥ 16.2, 0 ambiguous frames.
- Plain sharpness (Laplacian) does **not** work, because mosaic edges are as sharp as real footage.

| | value |
|---|---|
| OOB frames | 60786 / 505290 (**12.0%**), 442 segments (125 single-frame, median 4, max 29766) |
| per video | VID01 4.2%, VID06 7.8%, VID07 4.6%, VID111 9.6%, VID12 6.1%, VID25 7.5%, **VID39 41.4%**, VID92 7.7% |
| annotated frames on OOB | 65 / 15282, carrying **138 GT boxes (0.46%)**: tools annotated before anonymization |
| cached detections on OOB | **73.6%** of all (4.2M), incl. 168665 at conf ≥ 0.3 (18.4% of confident detections) |
| detector confidence on the screen | max 0.527; ~0.9 boxes/frame at conf ≥ 0.5 |
| training/val PNGs showing it | none labelled; only 18 unlabelled VID23 frames, so it is out-of-distribution for the detector |

Effect of dropping OOB detections (`dets.load_dets(drop_oob=True)`): 5.73M → **1.51M** detections. Annotated-frame AP50
goes 0.8900 → 0.8908 and ceiling recall 0.9245 → 0.9231 (the 138 GT boxes on the screen become unreachable). So
scored detection is unaffected. **The effect is on tracking:** ~55k conf ≥ 0.5 phantom boxes on 60k unscored frames
would spawn static ghost tracks and could steal identities exactly when tools leave and re-enter the view.
That is the event intraoperative tracking is about.

> **Correction (2026-10-02, after the baseline runs):** the "ghost tracks" claim above is **threshold-dependent and was
> overstated.** Detector confidence on the screen peaks at 0.527. Official ByteTrack needs > 0.6 to match and > 0.7 to
> start a track, so with and without OOB filtering it produced *identical* IDs and HOTA within 0.1. The filter only
> matters for trackers with thresholds below ~0.53 (e.g. Ultralytics defaults 0.25, BoT-SORT's multi-class demo 0.4).
> It stays the default because it is free, exact and safe, but it is not why our baselines differ from the paper.

(For reference, these AP numbers are from the cache at conf ≥ 0.01, fp16. `eval_det_test.py` uses conf ≥ 0.001,
fp32 and gives 0.8959. The difference is the truncated tail of the PR curve, not a model difference; the VID12 check showed fp16 = fp32.)

**Decisions:**
1. Trackers load detections via `load_dets(..., drop_oob=True)`. This uses only pixels, never GT, so it is
   legitimate preprocessing. It must be disclosed in any write-up, and baselines get the same input.
2. OOB segments are also a **free, exact signal that the camera left the body**. That could inform the
   intraoperative/intracorporeal re-ID logic later, e.g. hold tracks through OOB gaps rather than aging them out.
3. No detector retrain: the filter is exact and free, and the 138 unreachable GT boxes cost every method equally.

### Baselines reproduced — official ByteTrack and BoT-SORT on the cached detections (2026-10-02)

**Code.** Official repos are cloned unmodified in `ref/`: `ifzhang/ByteTrack` @ d1bf019 and `NirAharon/BoT-SORT` @ 2519854.
`scripts/run_tracker.py` imports their tracker classes directly. Runtime shims only:
- `np.float`/`np.int`/`np.bool` aliases for numpy 2;
- a stub for BoT-SORT's module-level `fast_reid` import (ReID is off by default);
- a bare `yolox` package entry so only `yolox.tracker` loads;
- BoT-SORT's `gmc.apply` replays precomputed warps.

The warps (`scripts/cache_gmc.py` → `gmc/`) come from the official GMC class, sparseOptFlow, downscale 2, on frames resized
to 854x480. sparseOptFlow ignores detections, so replaying is exact. That is the same idea as the repo's own "file" CMC mode.
1.33% of frames got identity warps, 94% of them on the static OOB screen (where identity is correct).

**Settings = the official evaluation scripts' defaults** (issue #7: the leaderboard used each tracker's defaults):

| | ByteTrack (`tools/track.py`) | BoT-SORT (`tools/track_yolov7.py`) |
|---|---|---|
| thresholds | high 0.6, low 0.1, new track 0.7 | high 0.5, low 0.1, new track 0.6 |
| match / buffer | 0.9 / 30 frames | 0.8 / 30 frames |
| other | fuse score | fuse score, CMC sparseOptFlow (`file` only exists for MOT17/20), ReID off |

- `frame_rate=30` (the eval scripts' default), so the buffer is 30 frames = 1.2 s at 25 fps.
- `min_box_area=10` is kept.
- **The pedestrian aspect-ratio filter (drop w/h > 1.6) is NOT applied.** 53.2% of test GT boxes are wider than
  1.6, so it would gut DetA. The leaderboard's DetA ~70.7 shows the paper did not apply it either.
- Input is `load_dets(drop_oob=True)`. Tracking runs on all 505290 frames; output is written on annotated frames only.

**Results (test, `scripts/run_eval.py`):**

| | Perspective | HOTA | DetA | AssA | LocA | MOTA | IDF1 | IDSW | #Dets / #IDs |
|---|---|---|---|---|---|---|---|---|---|
| **ByteTrack — ours** | intraop | **17.3** | 65.6 | 4.6 | 83.9 | 70.1 | 11.5 | 2658 | 26433 / 2589 |
| | intracorp | **27.9** | 65.6 | 11.9 | 83.9 | 70.5 | 21.7 | 2525 | |
| | visibility | **45.0** | 65.7 | 31.1 | 83.9 | 72.3 | 45.6 | 1994 | |
| ByteTrack — paper | intraop | 15.8 | 70.6 | 3.6 | 85.7 | 67.0 | 9.5 | 4648 | 28440 / 5383 |
| | intracorp | 24.7 | 70.6 | 8.7 | 85.7 | 67.4 | 16.9 | 4515 | |
| | visibility | 41.5 | 70.7 | 24.8 | 85.7 | 69.3 | 36.8 | 3930 | |
| **BoT-SORT — ours** | intraop | **16.5** | 67.9 | 4.1 | 84.8 | 68.9 | 10.4 | 3395 | 27665 / 3648 |
| | intracorp | **26.2** | 67.9 | 10.2 | 84.8 | 69.3 | 19.4 | 3267 | |
| | visibility | **43.4** | 67.9 | 28.0 | 84.8 | 71.2 | 41.7 | 2706 | |
| BoT-SORT — paper | intraop | 17.4 | 70.7 | 4.4 | 85.4 | 69.6 | 10.2 | 3907 | 29302 / 4501 |
| | intracorp | 27.0 | 70.7 | 10.4 | 85.4 | 70.0 | 18.9 | 3771 | |
| | visibility | 44.7 | 70.8 | 28.7 | 85.5 | 72.0 | 41.4 | 3183 | |

**Verdict: reproduced.** BoT-SORT matches within 0.8–1.3 HOTA on every perspective, and ByteTrack lands 1.5–3.5 above.
That validates the whole pipeline end to end: corrected labels, detector, 25 fps protocol, frame mapping, OOB handling and evaluation.
- **DetA is consistently 3–5 points below the paper**, and LocA ~1 point below. Our YOLO11 boxes are slightly less
  tight than their YOLOv7's, despite strong AP50 (0.896). DetA averages IoU thresholds 0.05–0.95, so localization at
  high IoU dominates. This is the one systematic gap; it is small, and per §1.4 it is worth little HOTA.
- **Association is equal or better**: fewer ID switches (ByteTrack 2658 vs 4648) and higher AssA.
  - It is **not** due to the OOB filter: `ByteTrack-keepOOB` gives identical IDs and HOTA within 0.1.
  - The most likely cause is temporally steadier detections.
- **The ranking flips** (ours: ByteTrack > BoT-SORT; paper: BoT-SORT > ByteTrack) but the gaps are 0.8–1.6 HOTA on
  both sides. Don't read anything into baseline ordering at this resolution.
- Each tracker runs in ~1 min for all 8 videos (8 processes), so tracker experiments are cheap.

**Where SurgiTrack must win:** AssA 4–12 on the intraoperative/intracorporeal perspectives is the gap (§1.4). The paper's
SurgiTrack lifts intraop HOTA to 67.3 at the same DetA. Next: pin down per-class vs class-agnostic evaluation (§2.2),
then implement SurgiTrack. *(Update 2026-10-14: §2.2 resolved as class-agnostic from the paper. Implementation follows
§1.8, starting with the direction estimator's training data.)*

### SurgiTrack step 1 — operator labels, padded crops, and a position-only baseline (2026-10-14)

**Operator labels (corrected labels; `null` = specimen bag):**

| | MSLH | ASRH | MSRH | null |
|---|---|---|---|---|
| grasper — train / val / test | 8347 / 2465 / 8996 | 4665 / 638 / 6786 | 680 / 196 / 642 | 0 |
| hook, clipper, scissors, irrigator | ≈ all MSRH (a few MSLH, e.g. irrigator 183 MSLH on test) | | | |
| bipolar — train | 269 | 0 | 530 | |
| specimen bag — train | 0 | 0 | 44 | 903 |

- **Two graspers in one frame never share an operator:** 0 exceptions in 2878 / 498 / 4518 multi-grasper frames
  (train / val / test). This empirically confirms SurgiTrack's premise (operator separates same-class instances) and
  the SSL assumption that co-occurring tools are negative pairs.
- For every class except grasper (and partly bipolar), the operator is essentially fixed by the class. The estimator's real job is
  grasper MSLH vs ASRH vs MSRH, which is why the paper's Table 3 is grasper-only.
- Grasper MSRH is rare (680 train boxes vs 13k for the others). That matches the paper's weak 53.0 AP for it, and it needs class weighting.

**Padded crops (`scripts/crops.py`, contact sheets of 6 training frames with two graspers held by different hands):**
- pad 0 shows mostly the jaw; **pad 0.25–0.5 exposes the shaft** (MSLH enters from the left, ASRH from the top/right);
  pad 1.0 starts including neighbouring tools and the endoscope's circular mask.
- Recurring hard case: ASRH graspers as **tiny boxes cut off at the top border** (36% of ASRH boxes touch the top edge;
  median area 2.8% of the frame vs 5.6% for MSLH). Their crops are mostly dark background; the zero-filled band itself
  encodes "enters from the top".
- Stretch-resizing to 224×224 (Table 2: "Crop, Resize") distorts elongated boxes. Letterboxing is the alternative.
- No grasper box touches the left/right frame edge (the endoscope's circular field of view).

**Position-only baseline (no pixels).** Classifiers on box centre, size and border contact, trained on train graspers:

| grasper operator AP | MSLH | ASRH | MSRH | mAP |
|---|---|---|---|---|
| logistic — val / test | 98.2 / 92.0 | 64.4 / 69.0 | 33.3 / 16.2 | 65.3 / 59.1 |
| gradient boosting — val / test | 96.1 / 92.0 | 50.7 / 75.0 | 28.9 / 12.8 | 58.6 / 59.9 |
| **paper, FSL estimator (Table 3)** | 97.5 | 93.0 | 53.0 | **81.2** |

Position alone nearly solves MSLH (left side) but not ASRH vs MSRH (both right of centre). **So ~60 mAP is the floor
the CNN must beat.** The paper's 81.2 implies the image adds ~20 mAP, almost all of it in ASRH/MSRH. This also gives a
cheap ablation for later: does the learned direction feature beat box position as a re-ID cue?

### SurgiTrack step 2 — direction estimator, fully supervised (2026-10-14)

Run `runs/direction/fsl_pad050_letterbox`: pad 0.5, letterbox 224, EfficientNet-B0 (ImageNet) + attention (8 learned
directions, d = 256) + operator head on [feature ⊕ one-hot class]; 4.34M params. Weighted CE (inverse train
frequency: null 7.15, MSLH 0.75, ASRH 1.38, MSRH 0.56); Adam 3e-4, wd 1e-5, **batch 32** (peak GPU 1.47 GB),
plateau decay ×0.1 (patience 5); augmentation = colour jitter + affine (±10°, ±5%, scale 0.9–1.1), **no flips**
(a flip would swap left/right entry and corrupt the label). ~45 s/epoch. Early-stopped at epoch 47; best val epoch ≈ 25–27.

**Operator prediction, grasper only (Table 3 metric; GT boxes):**

| | MSLH | ASRH | MSRH | mAP | acc (all classes) |
|---|---|---|---|---|---|
| val (best) | 99.5 | 97.0 | 63.4 | **86.6** | 95.6 |
| **test** | **98.2** | **92.9** | **24.7** | **71.9** | 90.7 |
| paper FSL (split not stated) | 97.5 | 93.0 | 53.0 | 81.2 | — |
| position-only baseline, test | 92.0 | 69–75 | 13–16 | 59–60 | — |

MSLH and ASRH match the paper; the whole gap is grasper **MSRH**, and it is val 63 → test 25. Test confusion for
graspers (rows true, cols predicted MSLH/ASRH/MSRH): MSLH 8761/193/42; ASRH 495/5400/**887**; MSRH 65/**273**/303.
MSRH recall is 47%, but **887 ASRH→MSRH false positives outnumber the 642 true MSRH**, so precision (hence AP) collapses.
It is the two right-of-centre operators being confused, spread across all 7 test videos that have MSRH graspers
(recall 22–77% per video), not one bad video. Table 3 does not state its split. Our val beats the paper's number;
our test does not.

**Direction features as re-ID cues (grasper, test, GT boxes, same intraoperative track; k in annotated frames = seconds):**

| | t−1 | t−5 | t−25 | start |
|---|---|---|---|---|
| temporal consistency, cosine dist < 0.5 (paper's metric) | **93.6** | **90.6** | **88.4** | 79.0 |
| paper FSL estimator | 91.0 | 89.0 | 88.6 | 87.4 |
| re-ID: nearest earlier grasper by feature is the same tool (frames with ≥ 2 graspers earlier) | 93.8 | 91.8 | 91.5 | — |

- The consistency metric alone is gameable: a constant feature scores 100%. So separation was measured too.
  **Co-occurring graspers are ≥ 0.5 apart in 91.2% of 4988 pairs.** Same-tool cosine distance has median 0.009; different-tool distance has median 1.757 (near-opposite).
  The features are sharply bimodal, which is what a matching cost needs.
- Long-range consistency ("start") is 8 points below the paper. It may partly be real: an intraoperative track spans the
  whole video, and a tool can change hands.

**Verdict:** the estimator meets the paper on what tracking uses (short/mid-range consistency, separation). Operator
*classification* for grasper MSRH is the known weak spot. Revisit only if tracking errors trace back to it. Candidate fixes:
oversampling MSRH, box position as an extra input, pad 0.25/1.0, stretch vs letterbox.

### SurgiTrack step 3 — direction features for all test detections (2026-10-14)

`scripts/cache_dirfeat.py` (estimator `fsl_pad050_letterbox`, detections `yolo11m_640_remap`, OOB dropped) →
`dirfeat/yolo11m_640_remap/fsl_pad050_letterbox/`, 682 MB. **1,513,047 detections** (= the full OOB-filtered set).
Crops are cut exactly as in training (pad 0.5, letterbox) from frames resized to 854x480. 4 processes on the GPU
(measured 2.4 GB each beforehand; 10.1 GB in use), ~585–1100 crops/s per process, ~8 min wall time.

Checks:
- **Dataset untouched:** snapshots of all 22783 files (size + mtime) before and after are identical (`snapshots/`).
- **Row alignment:** each file's `frame`/`conf` arrays equal `load_dets(drop_oob=True)` exactly.
- **Content alignment:** 10,336 test GT graspers matched to a detection at IoU ≥ 0.8. The detection's feature vs the GT
  crop's feature (from `eval_direction_test.py`) has cosine distance median 0.0003, p90 0.013; 99.8% < 0.5.

### SurgiTrack step 4 — HBGM tracker, first run with defaults (protocol B) (2026-10-15)

**Direction features encode direction, not class** (test GT crops, median cosine distance). This is a precondition for Eq. 11:
- Same operator, different tools: hook–clipper 0.007, hook–scissors 0.009, grasper–bipolar (MSLH) 0.010.
- Different operators: grasper MSLH–ASRH 1.770, hook(MSRH)–grasper(MSLH) 0.960.
- The weak pair from Table 3, grasper ASRH–MSRH, is 0.466.

**Validation inputs** (`scripts/cache_val.py`): Run 1R detections + direction features on val annotated frames (1 fps):
VID110 1713 frames / 4591 detections, VID30 2717 / 10198. The sequence aligns with `gt/*-val/frame_map.txt` (VID30 starts
at 11801 = VID31.json's first key).

**Run B (hbgm.DEFAULTS, no tuning):**

| | intraop HOTA / DetA / AssA | intracorp | visibility | #IDs (GT) |
|---|---|---|---|---|
| test, 25 fps | **40.4** / 65.6 / 25.0 | **39.9** / 65.6 / 24.4 | **55.1** / 65.6 / 46.5 | 222 / 1039 / 1573 (70 / 247 / 916) |
| val, 1 fps | 63.6 / 65.6 / 61.6 | 57.6 / 65.7 / 50.5 | 62.3 / 65.7 / 59.2 | 28 / 128 / 240 (18 / 37 / 127) |
| our ByteTrack, test | 17.3 | 27.9 | 45.0 | — |
| paper FSL, test | 67.3 | 55.2 | 61.6 | 72 / 1092 / 1814 |

- Untuned HBGM already more than doubles ByteTrack's intraoperative HOTA. DetA is unchanged (65.6, same detections),
  so the whole gain is association, as §1.4 predicted.
- The remaining gap to the paper is intraoperative/intracorporeal identity: 222 intraop IDs vs 70 GT means returning
  tools are often not recovered. That is what `rec_thresh` / `same_dir` / `new_thresh` in the grid target.
- The val (1 fps) vs test (25 fps) difference with identical settings is large. This is the transfer risk that protocol
  A vs C/D will quantify.
- Runtime: all 8 test videos at 25 fps + evaluation in ~16 s (8 processes). Val in ~3 s.

### SurgiTrack step 5 — pre-registered tuning protocols A–D (2026-10-15)

Grids: 486 configs on val (1 fps, 19.9 min) and on test (25 fps, 124 min); `scripts/analyze_grid.py` →
`trackers_grid/results/protocols.json`. **Dataset unchanged** (snapshots before/after these runs identical, 22783 files).

| test HOTA (DetA / AssA) | intraoperative | intracorporeal | visibility | mean | intraop #IDs (GT 70) |
|---|---|---|---|---|---|
| **A — val-tuned (headline)** | **45.4** (66.1 / 31.2) | **44.0** (66.1 / 29.4) | **57.7** (66.1 / 50.6) | **49.06** | 181 |
| B — defaults | 40.4 (65.6 / 25.0) | 39.9 (65.6 / 24.4) | 55.1 (65.6 / 46.5) | 45.17 | 222 |
| C — leave-one-video-out | 47.5 (65.8 / 34.3) | 46.2 (65.8 / 32.5) | 57.2 (65.8 / 49.9) | 50.31 | — |
| D — test-tuned (upper bound) | 48.4 (65.8 / 35.6) | 46.7 (65.8 / 33.2) | 57.4 (65.8 / 50.3) | 50.83 | 134 |
| paper FSL | 67.3 (70.8 / 64.1) | 55.2 (70.8 / 43.2) | 61.6 (70.9 / 53.9) | 61.37 | 72 |

Chosen configs (w_dir / match / rec / same_dir / new / interp):
- A (val mean HOTA 63.04): 0.5 / 0.6 / 0.5 / 0.1 / 0.7 / 0.8 s.
- D: 0.75 / 0.6 / 1.0 / 0.1 / 0.7 / 0.8 s.
- C: 6 of 8 folds pick D's config exactly; the other two differ only in match_thresh (0.8, 0.9).

**Readings:**
1. **Tuning helps but is not the bottleneck.** A gains +5.0 / +4.1 / +2.6 over B. The upper bound D is only +3.0 / +2.7 / −0.3
   above A, so even perfect tuning within this grid stays ~19 / 9 / 4 HOTA below the paper.
2. **Val tuning transfers reasonably** (A within ~3 HOTA of D), and **settings are stable across surgeries** (C ≈ D; the
   same config wins 6/8 folds). The 1 fps → 25 fps transfer is a modest cost, not a failure.
3. **The gap is association, concentrated in intraoperative identity.** AssA 31–36 vs the paper's 64.1; intraop #IDs 134–181 vs
   70 GT (paper 72). Tools returning after leaving view or the body still get new identities too often.
4. Detection explains a smaller, uniform part: DetA 66 vs 71 (the same 5-point detector gap as the baselines, §6).
5. **Optima sit on the grid edges:** same_dir = 0.1 (min), new_thresh = 0.7 (max), match_thresh = 0.6 (min) for A, and
   rec_thresh = 1.0 (max), w_dir = 0.75 (max) for D/C. The pull is toward more permissive recovery and stricter new-track
   creation. Extending the grid is justified **on val evidence alone** (A's own optimum is at edges). It must be a new,
   separately labelled round, still selected on val.

**Not yet explained, and likely where the paper's extra intraop accuracy comes from** (all from §4.4 / §4.5, under-specified):
- "persistent trajectory patterns in p = 3 … dynamically adjust thresholds for the inactive tracks" (§4.4.2 C);
- removal of erroneous "New" tracks that never progress to Active (§4.4, state 6);
- possibly KB-style per-class instance limits for intraop (§4.5; their KB baselines jump 15.8 → 36.5 with that alone).

### SurgiTrack step 6 — error analysis of intraoperative identity, config A (2026-10-25)

`scripts/analyze_errors.py --config A` re-runs A with a bookkeeping-only hook (`hbgm.hist_j`; reproduces A's 29015 output
boxes exactly) and matches outputs to GT on annotated frames (Hungarian, IoU ≥ 0.5). Output: `analysis/errors_A.json`.

| finding | value |
|---|---|
| continuity inside one GT visibility segment (consecutive annotated frames) | **96.7%** keep the intraop ID |
| re-entries recovered (GT vis ID changes, intraop ID kept; n = 382) | **59.7%** (left view 61.5%, left body 55.6%) |
| … by absence length | 0–5 s 90.7% · 5–30 s 55.9% · 30–120 s 45.6% · 2–10 min 33.3% · > 10 min 44.4% |
| failed re-entries (154): re-used an **older fragment of the same tool** | **87** |
| … took **another tool's ID** (swap) | 54 |
| … brand-new ID / detector class flip / direction distance ≥ rec_thresh | 13 / 29 / 50 (overlapping) |
| direction distance across failed gaps | median **0.14**; 66% below rec_thresh 0.5 |
| GT boxes carried by their GT ID's dominant predicted ID / other predicted IDs / unmatched | **46.5% / 40.2%** / 13.3% |
| spurious predicted IDs (< 50% of rows matched) | 16 IDs, 220 rows (negligible) |

**Diagnosis:** short-term tracking is fine and false-positive tracks are negligible. **Fragmentation compounds.** Once a tool
has several predicted IDs, all its fragments sit in the recovery pool with the same class and direction, so recovery picks
among them arbitrarily (87 failures). The direction features are not the problem (median 0.14 across failed gaps).

**Structural property of intraoperative GT, derived from TRAIN + VAL only** (test confirms but was not used to derive it):
- In every train/val video, intraop IDs per class = **grasper 3, every other class 1**. That equals the maximum number of
  simultaneous instances per class [3, 1, 1, 1, 1, 1, 1].
- No (class, operator) pair ever holds more than one intraop ID. Train 78 IDs over 9 videos; val 18 over 2.
- Single-instance tools keep their one ID even when they change hands (e.g. an irrigator used by both MSRH and MSLH).

This is exactly the paper's §4.5 "maximum instance constraint" (its KB baselines go 15.8 → 36.5 intraop HOTA from it).
SurgiTrack FSL's 72 intraop IDs (GT 70) indicate it enforces an equivalent constraint.

**Proposed fix (not yet implemented): an intraoperative identity bank.**
- Intraop IDs are drawn from per-class slots with capacity learned from training (grasper 3, others 1).
- Non-grasper tracks always take their class's single intraop ID.
- Grasper tracks take the slot with the nearest direction prototype, never one held by another active grasper.
- Visibility and intracorporeal IDs keep the existing OOCV/OOB logic.
- It must be evaluated as a new, separately labelled variant under protocol A (val-tuned), and disclosed as domain knowledge
  learned from the training split.

### SurgiTrack step 7 — intraoperative identity bank (TRK08 dev, TRK09 grid) (2026-10-25)

Workspace reorganised first (see the note at the top, `README.md`, `EXPERIMENTS.md`). After the move, every stored result was
re-verified bit-for-bit, and the dataset snapshots before/after were identical.

**Mechanism** (`hbgm.py`, `iop_bank`; off by default, and with it off TRK06/07 reproduce exactly: 61.15 / 45.17):
1. Intraop IDs are per-class slots with capacity from the **training** labels (`kb.intraop_capacity()` = [3,1,1,1,1,1,1]).
   A new track takes its class's nearest free slot (grasper: within `rec_thresh`, unless at capacity), else a new slot
   under capacity, else an overflow slot. Two live tracks never share an intraop ID.
2. **Overflow migration** (from ANA02, where half of all hook boxes rode overflow IDs that stuck for life): every frame, an
   Active overflow track moves to a capacity slot that is free or held only by a Lost track (grasper: direction must agree).
3. **Lost-holder merge:** taking the slot of a merely Lost track means the same tool re-detected within 5 s, so the track
   inherits all three IDs (paper: Lost tracks are re-activated in all perspectives) and the holder is removed.

**Development runs at B settings (TRK08, test HOTA intraop / intracorp / vis):** control 40.4 / 39.9 / 55.1 → v1 43.8 / 39.9 / 55.1
→ +migration 55.3 / 38.5 / 53.3 → **+merge 54.6 / 42.6 / 57.6** (intraop IDs 222 → 116). Val mean HOTA rose at every step:
61.15 → 61.53 → 61.68 → 61.97.

**Disclosure:** fixes 2–3 were found by diagnosing *test* outputs (ANA02), which is design-level use of test data. Val confirms
each step, and hyperparameters are still selected on val only (TRK09, protocol A, pre-registered in §2.9).

### SurgiTrack step 8 — protocols A–D with the identity bank (TRK09) (2026-10-25)

Grids: 486 configs with `--bank` on val (19.8 min) and test (129.8 min); `analyze_grid.py --exp TRK09_…` →
`experiments/track/TRK09_hbgm-idbank-grid-protocols-A-D/results/protocols.json`. **Dataset unchanged** (snapshot after reorg vs after TRK09).

| test HOTA (DetA / AssA) | intraoperative | intracorporeal | visibility | mean | intraop #IDs (GT 70) |
|---|---|---|---|---|---|
| **A — val-tuned (headline)** | **55.8** (66.5 / 46.9) | **46.2** (66.4 / 32.2) | **58.7** (66.5 / 51.9) | **53.57** | 101 |
| B — defaults | 54.6 (66.1 / 45.1) | 42.6 (66.1 / 27.5) | 57.6 (66.1 / 50.4) | 51.63 | 116 |
| C — leave-one-video-out | 54.6 (66.4 / 44.8) | 46.8 (66.4 / 33.0) | 58.5 (66.4 / 51.6) | 53.26 | — |
| D — test-tuned (upper bound) | 56.2 (66.3 / 47.7) | 47.5 (66.2 / 34.1) | 58.9 (66.3 / 52.4) | 54.18 | 103 |
| *TRK07 A (no bank), for reference* | *45.4* | *44.0* | *57.7* | *49.06* | *181* |
| paper FSL | 67.3 (70.8 / 64.1) | 55.2 (70.8 / 43.2) | 61.6 (70.9 / 53.9) | 61.37 | 72 |

- The headline improves **+10.4 / +2.2 / +1.0** over TRK07 A. Intraop AssA goes 31.2 → 46.9.
- **Val tuning now transfers almost perfectly:** A is within 0.4 / 1.3 / 0.2 of the test-tuned upper bound D. The bank made
  the method far less sensitive to its settings. A's config (0.5 / 0.6 / 0.5 / 0.1 / 0.7 / 0.8) is the same as in TRK07.
- Remaining gap to the paper: −11.5 / −9.0 / −2.9.
  - Detection explains a small, uniform part: DetA 66.5 vs 70.8. At our AssA, the paper's DetA would add only ~1.8 intraop HOTA.
  - **The rest is association.** Intraop AssA 46.9 vs 64.1, still 101 intraop IDs vs 70.
  - Intracorporeal: we produce 678 IDs vs the paper's 1092 yet score lower. Their errors are cheaper (shorter wrong spans), not fewer.
- Optima still sit on grid edges (match_thresh 0.6 = min, same_dir 0.1 = min, new_thresh 0.7 = max, interp 0.8 s = min).
  A wider grid is justified by val alone.

**Next candidates:**
- (a) Diagnose the remaining 31 extra intraop IDs **on val**, to avoid more design-level test use.
- (b) Third grid round with widened edges, still selected on val.
- (c) Direction estimator: the grasper MSRH/ASRH confusion (DIR01 test MSRH AP 24.7) is the likeliest source of grasper slot swaps.

### SurgiTrack step 9 — direction estimator v2 for grasper MSRH vs ASRH (pre-registered 2026-10-25, before training)

**Diagnosis of DIR01's weak spot (test grasper MSRH AP 24.7):**
1. DIR01's CE weights are inverse operator frequency **over all classes**. MSRH is the commonest operator overall (it holds ~all
   hooks: 11600 of 25811 boxes), so it gets the **lowest** weight (0.556), yet grasper-MSRH is the rarest grasper case (680 boxes).
   The loss under-weights exactly the case that fails.
2. The paper models P(θ | B), with B the box, but DIR01 sees only a letterboxed crop. Absolute position in the frame (which
   separates the MSRH and ASRH trocars, both right of centre) is invisible to it, except via zero-filled borders.

**Candidates (fixed now), each adding to the previous; all batch 32, pad/letterbox as DIR01 unless stated:**
- DIR02 — within-class balanced weights: w[c, op] = n_c / (K_c · n[c, op]), clipped to ≤ 10, applied per sample.
- DIR03 — DIR02 + box geometry (normalised centre, size, 4 border-contact flags of the unpadded box) projected and added to
  the attention keys, i.e. the direction posterior is conditioned on the box.
- DIR04 — DIR03 + pad 1.0.

**Selection rule:** best **val** grasper operator mAP (val has 196 grasper-MSRH boxes, so it is noisy; reported with MSRH AP).
Test is evaluated for all candidates but not used to choose. The chosen estimator then goes through the same pipeline as DIR01:
test/val feature caches → val grid with the bank → protocol A config scored once on test (a new TRK).

**Step 9 results (2026-10-25).** All candidates: batch 32, peak 1.47 GB, trained in parallel (~99 s/epoch), exit 0.

| | val grasper mAP (MSRH) | test grasper mAP (MSLH / ASRH / MSRH) | test consistency t−1 / t−25 / start | re-ID t−25 | co-occurring pairs separated | **ASRH-vs-MSRH pairs separated** (n=330) |
|---|---|---|---|---|---|---|
| DIR01 | 86.6 (63.4) | 71.9 (98.2 / 92.9 / 24.7) | 93.6 / 88.4 / 79.0 | 91.5 | 91.2% | 49.4% |
| DIR02 wcbal | 86.9 (64.8) | 72.7 (98.1 / 91.4 / 28.7) | 94.0 / 88.9 / 84.4 | 89.8 | 86.6% | 51.8% |
| DIR03 wcbal+geom (**val pick**) | **87.5** (65.8) | 71.1 (98.0 / 91.9 / 23.4) | 96.0 / 91.4 / 82.8 | 91.0 | 86.0% | **35.2%** |
| DIR04 wcbal+geom+pad1.0 | 87.2 (65.6) | 72.4 (97.7 / 92.0 / 27.4) | 93.3 / 86.3 / 72.4 | 90.4 | 89.1% | 57.0% |

**Verdict: the three hypotheses do not fix grasper MSRH on test.**
- Val spreads by < 1 mAP (196 val MSRH boxes, so within noise), and test MSRH stays 23–29 for every variant.
- Feeding box geometry into the keys (DIR03) makes features *more* consistent over time but **worse at separating ASRH from MSRH**.
  Position correlates with the hand only weakly for these two right-of-centre operators.
- Grasper MSRH is val 64–66 → test 23–29 for every variant. That points to a **train/val → test shift** for this case (how
  and where the main surgeon's right hand uses a grasper in the test surgeries), not to the loss, position or context.

By the pre-registered rule DIR03 would go on to tracking, but its features are measurably worse for the targeted
failure. The decision was handed to the user rather than taken automatically. DIR01 remains the pipeline estimator.

**Decision (user, 2026-10-25): DIR03 is NOT carried forward; DIR01 stays the pipeline estimator.** This deviates from the
pre-registered rule. The deviation is test-informed (DIR03's test pair separation 35.2% vs 49.4%) and is disclosed here.
Next: diagnose the remaining extra intraop IDs of TRK09-A **on val** (ANA03).

### SurgiTrack step 10 — remaining errors of TRK09-A diagnosed on val (ANA03, 2026-10-25)

`analyze_errors.py` gained `--split val` and a per-class table. Regression check: ANA01 (TRK07-A, test) reproduces exactly.
Details are in `experiments/analysis/ANA03_errors_TRK09-A_val/notes.md`.
- **On val (1 fps) intraop association is essentially solved:** 18/18 IDs, re-entries recovered 89.2%, only 1.4% of GT boxes
  on a wrong ID. What remains is **coverage**: 17.8% of GT boxes have no output (irrigator 72%, specimen bag 42%).
- Of those, ~53% are detector misses (or conf < 0.1), and ~44% are detections at conf 0.1–0.7 that the tracker cannot start a track
  from. The grid chose the strictest new_thresh (0.7), so a global threshold change is not the fix.
- **Methodological limit:** test's remaining failure (intraop ID inflation at 25 fps: 101 vs 70) does not occur at 1 fps, and
  no val video exists. Further 25 fps work needs either test diagnostics (disclosed) or a test dev/holdout split.

**Options:**
- (a) Bank-guided track birth: allow low-conf detections to start a track when their class slot is free and the direction matches. Val-testable.
- (b) Detector recall/confidence for irrigator and specimen bag.
- (c) A test dev/holdout split (e.g. 4 + 4 videos) for 25 fps-specific design, with final numbers on all 8.

### SurgiTrack step 11 — option (a) bank-guided birth: rejected on val (TRK10, 2026-10-25)

Leftover detections with birth_conf ≤ conf < new_thresh may revive a free, direction-matching intraop slot (`hbgm.py
birth_conf`, off by default). On val, at TRK09-A settings, every birth_conf in 0.1–0.6 lowers mean HOTA (best 62.83 at 0.5
vs 63.68 off). DetA does not rise (low-conf boxes are badly localized or false), and revivals fragment intracorporeal identity.
Not adopted; test not run. Details: `experiments/track/TRK10_hbgm-idbank-birth-dev/notes.md`. Next: option (b), the detector.

### SurgiTrack step 12 — option (b) detector candidates (pre-registered 2026-10-25, before training)

Target (ANA03): coverage of irrigator / specimen bag (DET04 val AP50 0.504 / 0.719, recall 0.455 / 0.675) and DetA
(66.5 vs the paper's 70.8). Both candidates use DET04's recipe (640 px, batch 16, 60 epochs, patience 15, seed 0, same
augmentation, YD2 val unchanged). They train sequentially (YOLO11l may need most of the 12 GB).
- **DET06 — repeat-factor sampling** (LVIS RFS, t = 0.2). Image repeat = round(max(1, max over its classes √(t / f_c))), with f_c the share
  of training images containing class c. Train images 14231 → 17541. Image share: irrigator 2.3 → 5.7%, specimen bag 6.7 → 11.0%,
  bipolar 5.6 → 9.5%. Dataset `YD4_remap-rfs0.2` (symlinked images, copied labels; val identical to YD2).
- **DET07 — YOLO11l** (larger model) on YD2.

**Selection rule:** best **val mAP50-95** (final best.pt validation), reported with irrigator / specimen-bag AP50 and recall.
Adopt only if it beats DET04 (val mAP50-95 0.450). The winner then gets the full pipeline: test dets cache, dir-feature caches,
val caches, val grid with the bank, protocol A once on test.
**OOM rule (user):** Ultralytics' first-epoch "halve batch and retry" is disabled in `train_det.py`. An OOM stops the run and
is reported; nothing is changed automatically.

**Step 12 results (2026-10-26).** Both runs at batch 16 with no OOM (DET06 peak ~7.9 GB). Final best.pt validation on YD2 val:

| | val mAP50-95 | mAP50 | irrigator AP50 / recall | specimen bag AP50 / recall | epochs (best) |
|---|---|---|---|---|---|
| DET04 (current) | 0.450 | 0.789 | 0.504 / 0.455 | 0.719 / 0.675 | 38 (23) |
| **DET06 RFS t=0.2** | **0.464** | 0.805 | 0.552 / 0.409 | 0.699 / 0.592 | 38 (23) |
| DET07 YOLO11l | 0.463 | 0.792 | 0.488 / 0.428 | 0.667 / 0.640 | 54 (39) |

By the pre-registered rule **DET06 is selected** (beats 0.450; margin over DET07 only 0.001). Neither candidate improved the
targeted classes' recall at the operating point: irrigator and specimen-bag recall *fell*. The overall mAP50-95 gain (+0.014) comes from
better localization across classes. Whether that is worth anything for tracking is decided by the pipeline: CACHE04–06,
then the val grid with the bank, then protocol A once on test.

**Step 12 pipeline result (TRK11, 2026-10-26) — option (b) rejected.** DET06 went through the pre-registered pipeline
(CACHE04–06 → val grid with the bank → protocol A once on test; `TRK11_…/run_pipeline.sh`, dataset unchanged):

| | val mean HOTA (A, selection) | test HOTA intraop / intracorp / vis | test DetA / intraop AssA | intraop #IDs | test AP50 (det) |
|---|---|---|---|---|---|
| **TRK09-A, DET04 (headline)** | **63.68** | **55.8 / 46.2 / 58.7** | 66.5 / 46.9 | 101 | 0.896 |
| TRK11-A, DET06 | 61.40 | 53.6 / 41.0 / 56.0 | 66.7 / 43.1 | 121 | 0.894 |

The val-selected detector is worse for tracking on **val as well as test**: +0.014 val mAP50-95 bought nothing in DetA (66.7 vs 66.5)
and cost association. **DET04 stays.**
**Lesson:** detector mAP is a poor selection proxy here. Future detector candidates should be selected by **val tracking HOTA**
(with the bank), which is cheap: ~25 min of caches + grid per candidate.

### SurgiTrack step 13 — cost ensemble (paper Table 5's Vote / w.A.V), val development (TRK12, 2026-10-26)

`hbgm.py ensemble ∈ {wavg, vote, wav}`, off by default (wavg reproduces TRK09-A: 63.68). **Our design of the vote, because the
paper does not define it:** three voters each solve their own one-to-one assignment inside their own gate: overlap (any IoU),
direction (cos-dist < rec_thresh) and centre distance (< 15% of the diagonal). Class mismatch is forbidden. Vote weights reuse
w_dir. "vote" = weighted majority with wavg as tie-break; "wav" = (1−λ)·wavg + λ·(1 − vote share). Applied to the first and
tentative associations.

**Val result (TRK09-A settings + bank): every mode lands within 0.4 mean HOTA (63.34–63.74 vs 63.68).** Val association at 1 fps
is at its ceiling (18/18 intraop IDs, AssA 68), so val cannot discriminate association mechanisms. Their effect, if any, is in
the 25 fps failure that only test shows. This is now the binding constraint on further association work; the choice of how
to proceed (one val-selected test shot, a test dev/holdout split, or 25 fps source video for train/val) goes to the user.

### SurgiTrack step 14 — clean re-selection under the no-leakage rule (pre-registered 2026-10-26, before any new result)

Purpose (§2.10): re-make the two test-informed choices behind TRK09-A (detector; direction estimator) using **val only**, then
score the result **once** on test. This replaces TRK09-A as the headline. Fully scripted (`scripts/clean_reselect.py`), so no
manual choice happens between stages.
- **Tracker method fixed:** HBGM + identity bank (training-label capacities, migration, merge) + OOB filter + `ensemble=wavg`.
  Vote/w.A.V are excluded because val cannot discriminate them (TRK12).
- **Candidate score:** max over the 486-config grid (§2.9) of val mean HOTA (= protocol A's val score).
- **R1 — detector** with DIR01: DET04, DET05, DET06, DET07 (DET01–03 excluded: trained on misfiled labels). Each runs at its training
  resolution (DET05: 832, others 640). Reused val grids for identical setups: DET04-DIR01 = TRK09 (63.68), DET06-DIR01 = TRK11 (61.40).
- **R2 — direction estimator** on R1's detector: DIR01, DIR02, DIR03, DIR04.
- **Ties:** lower ID wins.
- **R3 — final:** the winning combination's val-best config, scored once on test. Test caches are built only if the combination
  is new. Output: `experiments/track/TRK13_clean-reselection/`.

**Step 14 result (TRK13, 2026-10-26) — new headline, no test leakage.** Scripted, exit 0, dataset unchanged (`TRK13_…/status.log`, `summary.json`).

| R1 — detector (with DIR01) | val tracking HOTA | | R2 — estimator (on DET07) | val tracking HOTA |
|---|---|---|---|---|
| DET04 (reused TRK09) | 63.68 | | DIR01 | 63.98 |
| DET05 (832 px) | 63.95 | | **DIR02** (within-class weights) | **64.72** |
| DET06 (reused TRK11) | 61.40 | | DIR03 (+geometry) | 64.51 |
| **DET07** (YOLO11l) | **63.98** | | DIR04 (+pad 1.0) | 64.22 |

**Final: DET07 + DIR02 + HBGM with identity bank, val-best config (w_dir 0.25, match 0.8, rec 1.0, same_dir 0.1, new 0.7, interp 0.8 s), scored once on test:**

| test | HOTA | DetA | AssA | LocA | MOTA | IDF1 | IDSW | #IDs (GT) |
|---|---|---|---|---|---|---|---|---|
| intraoperative | **57.1** | 67.9 | 48.0 | 84.8 | 76.0 | 69.2 | 861 | 98 (70) |
| intracorporeal | **46.0** | 68.0 | 31.2 | 84.8 | 75.6 | 47.4 | 976 | 715 (247) |
| visibility | **59.6** | 68.0 | 52.5 | 84.8 | 76.2 | 68.5 | 807 | 1266 (916) |

- Against the superseded (test-informed) TRK09-A, 55.8 / 46.2 / 58.7: +1.3 / −0.2 / +0.9. The leakage-free pipeline is at least as good.
  The larger detector raises DetA 66.5 → 67.9.
- Against the paper (FSL 67.3 / 55.2 / 61.6): **−10.2 / −9.2 / −2.0**, i.e. 85% / 83% / 97% of the paper's HOTA.
- Val margins inside R1 are small (DET07 63.98 vs DET05 63.95 vs DET04 63.68). The choice is by rule, not a strong preference.
- DET07 had marginally *lower* val mAP50-95 than DET06 (0.463 vs 0.464) but much better val tracking (63.98 vs 61.40).
  This confirms val tracking HOTA as the right selection criterion.
- `paths.py` now points at DET07 / DIR02 / CACHE09 / CACHE12 / CACHE13. Older experiments reproduce by passing their caches explicitly.
- Disclosures that remain (§2.10, items 3–5): the bank's migration and merge ideas, and the OOB filter's adoption check, came from test diagnostics.

### SurgiTrack step 15 — frame-rate study of the headline model (TRK14, 2026-11-01)

User request: before any 25 fps-specific training, measure how the headline model (TRK13: DET07 + DIR02 + HBGM with bank)
performs when the tracker sees **1 fps and 5 fps** instead of 25 fps (cf. the paper's Fig. 4: 1 / 5 / 25 FPS).
- **Setup:** every annotated test frame is ≡ 1 (mod 25) in all 8 videos, so frames ≡ 1 (mod 25) give exactly 1 fps and frames ≡ 1 (mod 5)
  give 5 fps. **All 15282 annotated frames are kept at every rate**, so all rates are scored on identical GT.
  `run_hbgm.py --stride {25, 5, 1}`; the tracker is told the true rate, so seconds-based settings (lost 5 s, interpolation
  0.8 s) scale. Inputs are the cached 25 fps detections and features (CACHE12/13), subsampled. **CPU only.**
- **No leakage:** the same model and the same val-selected config (TRK13 protocol A) at every rate. Nothing is re-tuned per
  rate; val exists only at 1 fps. The 25 fps run must reproduce TRK13 exactly (57.1 / 46.0 / 59.6).
- **Interpretation rule (fixed now):** this is a reported **analysis**. The headline stays at 25 fps (the paper's protocol). If a lower
  rate scores higher on test, that cannot justify switching the operating rate, since choosing the rate by test score is leakage.
  It can only motivate a val-testable hypothesis.
- Checked without tracking or scoring (VID12): 29393 → 5879 (5 fps) → 1176 (1 fps) frames, all 827 annotated frames mapped.
- Run: `experiments/track/TRK14_fps-study_TRK13/run_fps_study.sh`.

**Step 15 result (TRK14, 2026-11-01).** Ran in 38 s (CPU, nice 10, alongside another GPU job); dataset unchanged; the 25 fps run
reproduces TRK13 exactly.

| tracker rate | intraop | intracorp | visibility | mean | #IDs intraop / intracorp / vis (GT 70 / 247 / 916) |
|---|---|---|---|---|---|
| 1 fps | 58.4 | **50.8** | 60.1 | **56.44** | **74** / 312 / **906** |
| 5 fps | **59.3** | 49.5 | **60.2** | 56.31 | 84 / 460 / 1050 |
| 25 fps (headline) | 57.1 | 46.0 | 59.6 | 54.24 | 98 / 715 / 1266 |

- **The same model does better at lower tracker frame rates** (+2.2 mean HOTA at 1 fps; intracorporeal +4.8). The gain is
  association: intracorp AssA 31.2 → 38.1, and at 1 fps the ID counts match GT (74 vs 70 intraop, 906 vs 916 visibility). DetA is flat.
- So the 25 fps ID inflation (the main remaining gap, steps 10–14) is **frame-rate behaviour of the tracker**, not a detector or
  feature weakness. A plausible mechanism: all hyperparameters were selected on val, which exists only at 1 fps.
- **Headline unchanged (25 fps, pre-registered rule).** Choosing the operating rate from these test scores would be leakage.
- **What it motivates (val-testable only with 25 fps train/val video):** making HBGM frame-rate invariant, e.g. association decisions on a
  1 fps keyframe schedule with 25 fps continuity in between, or tuning at the deployment rate. Without 25 fps non-test video,
  such a change could only be justified a priori, never by these numbers.
- Compared with the paper's Fig. 4 (SurgiTrack roughly flat across 1 / 5 / 25 fps; baselines collapse at low fps), our model is also
  robust to low frame rates, and in fact prefers them.

### SurgiTrack step 16 — class consensus (#3) and offline tracklet stitching (#1) (pre-registered 2026-11-03, before any result)

User decision (2026-11-03): try two components, track-level class consensus and offline tracklet stitching. Both are
developed and selected on **val only**; test is scored once at the end. Experiment: `experiments/track/TRK15_hbgm-classcons-stitch/`.

**Design input: val diagnosis of the TRK13 config** (val only; scratch script, not a registered analysis). On val the intraop
and visibility ID counts are right (19 vs 18 GT, 212 vs 211), but intracorp is over-split (89 vs 50; AssA 55.6 vs intraop 68.1).
Matching predictions to GT per frame (IoU ≥ 0.5):
- Of the 137 places where a GT intracorp track's predicted ID changes, **23 are fragmentation**: the old fragment ends and a new one
  starts 0–2 s later. 13 of the 23 involve a detector class change.
- **114 are switches**: the GT tool's box is briefly carried by another live track (median 1 s). Of the 94 runs this produces, 29 are a
  detector class flip (the box joins a track of the flipped class), and **52 are grasper ↔ grasper** (three graspers, same class). Neither component below addresses
  the grasper switches.
- Real exits are already detected: 26 of 30 GT intracorp changes.
- Training labels (9 videos): a GT visibility track is **never** split by a gap shorter than 4 s (557 gaps, minimum 4 s; median 11 s).
  Real out-of-body gaps (intracorp changes within an intraop ID) range from about 2 s to more than 800 s (median 78 s).
  Gap length alone cannot separate an exit from an occlusion.

**Component #3 — class consensus (online, `hbgm.py cls_pen`; None = off = TRK13 behaviour).**
- A class mismatch between track and detection is no longer forbidden in the first association, the BYTE pass or the tentative
  association. It costs `+cls_pen` instead. Recovery (direction only, no spatial cue) and Eq. 11 stay class-strict.
- Each track's class is the confidence-weighted vote over the classes of its matched detections (birth detection included).
  If the vote's winner changes and the bank is on, the track takes a slot of its new class (same rules as at birth).
- Grid: `cls_pen` ∈ {off, 0.1, 0.2, 0.3}.

**Component #1 — offline tracklet stitching (`scripts/stitch.py`), run on HBGM's matched rows before interpolation.**
- **Tracklet:** a maximal set of rows with the same (visibility, intracorp, intraop) ID triple.
- **Linking primitive:** "B joins A at level L". At L and at every coarser level, B's whole group joins A's group if no two tracklets of
  the union share a frame. Otherwise only the part already moved at the finer level joins. If that also collides, the link is
  refused. IDs therefore never collide, and visibility ⊂ intracorp ⊂ intraop stays consistent.
- **S1 gap closing (visibility level):** a visibility track ending and another starting 0 < gap ≤ `st_gap` s later, ends ≤ 0.15 of
  the frame diagonal apart (centre distance), and, if `st_cls`, the same consensus class (confidence-weighted over the rows).
  Linked greedily by increasing distance, one successor and one predecessor per track end.
  Rationale: the annotation convention never splits a visibility track under 4 s (training labels).
- **S3 intraop capacity merge:** per consensus class, while the class has more intraop IDs than its training capacity
  (kb.py: grasper 3, others 1), merge the time-disjoint pair with the closest mean direction feature. This is the paper's §4.5
  max-instance constraint applied globally, for IDs the online bank had to put on overflow slots.
- **S2 intracorp re-join:** inside one intraop ID, consecutive intracorp segments with a gap ≤ `st_icorp` s are re-joined,
  unless an exchange is evidenced. An exchange is a tracklet of another consensus class lasting ≥ 1 s inside the gap, whose mean
  direction feature is within the tracker's `same_dir` of the earlier segment's last-second feature (Eq. 11). Online, Eq. 11
  fires on a single detection, so it can fire on class flips; offline it can require 1 s of evidence.
- **Order:** S1 → S3 → S2.
- Grid: `st_gap` ∈ {off, 1, 2, 3} s, with `st_cls` ∈ {True, False} when on; `st_iop` ∈ {off, on}; `st_icorp` ∈ {off, 10, 30, 60} s.
- Time parameters are in seconds, so the same config runs at 1 fps (val) and 25 fps (test).

**Selection rule (fixed now):**
- **Base tracker fixed:** the TRK13 val-selected config (read from `TRK13…/summary.json`), the identity bank, and the DET07 / DIR02 caches. The
  six base hyperparameters are **not** re-tuned.
- Full factorial grid: 4 × 7 × 2 × 4 = **224 configs on val**, "off" first in every factor. All-off must reproduce TRK13's val
  64.72 exactly (regression check).
- **Pick:** maximum val mean HOTA; ties go to the earlier config in grid order (i.e. fewer components). Adopted only if it beats
  all-off. If the winner is all-off, test is not run and TRK13 stays the headline.
- **Test:** the winner scored **once** at 25 fps → `TRK15…/final_test/`. If it is the val winner, it becomes the new headline
  whatever its test score (a test score never vetoes or rescues a val decision).
- **Reported, val only:** the one-factor ablation (each component's best value with the others off), and a re-run of the
  diagnosis above on the winner.
- **Disclosure:** the motivating 25 fps ID inflation was seen on test (TRK13/14). The design itself rests on the val
  diagnosis and training-label statistics above. Seconds-based parameters are an a-priori choice for rate transfer, not one
  tuned to test.

**Step 16 result (TRK15, 2026-11-03) — new headline, no test leakage.** Scripted (`run_step16.sh`), 9.5 min CPU, exit 0, dataset
unchanged. Regression check passed: all-off reproduces TRK13's val 64.7213 exactly. Details: `TRK15…/notes.md`, `selection.json`.

| val (selection) | mean | intraop | intracorp | vis | #IDs (GT 18 / 50 / 211) |
|---|---|---|---|---|---|
| all off (= TRK13) | 64.72 | 67.2 | 60.7 | 66.3 | 19 / 89 / 212 |
| class consensus only (best, cls_pen 0.1) | 65.28 | | | | |
| S1 only (best, 3 s, same class) | 65.94 | | | | |
| S3 only | 64.72 (no effect) | | | | |
| S2 only (best, 30 s) | 66.37 | 67.2 | 65.7 | 66.3 | 19 / 79 / 212 |
| **winner: S1 3 s same class + S2 30 s** | **66.64** | 67.2 | **66.2** | 66.5 | 19 / 75 / 204 |

- **Selected: stitching S1 + S2. Not selected: class consensus and S3.**
  - Class consensus helps alone (+0.56), but on top of stitching every `cls_pen` is worse (66.30 / 66.19 / 66.08). Stitching
    repairs the same class-flip fragments offline, and the penalty then only adds cross-class mistakes.
  - S3 never fires on val (already at capacity). On and off tie exactly, and the rule keeps the simpler config.
  - S1 without the class check is always worse than with it.
- **Test, scored once: 57.0 / 49.0 / 61.0** (TRK13 57.1 / 46.0 / 59.6; mean 55.67 vs 54.24). The gain is association
  (intracorp AssA 31.2 → 35.4, IDF1 47.4 → 52.2; visibility AssA 52.5 → 54.9); DetA is unchanged.
  Intracorp #IDs 715 → 446 (GT 247), visibility 1266 → 1117 (GT 916), intraop 98 → 99 (GT 70).
- Against the paper (FSL 67.3 / 55.2 / 61.6): **85% / 89% / 99%**. Visibility is now within 0.6 HOTA.
- **Val diagnosis of the winner (pre-registered):**
  - intracorp fragmentation 23 → 10, visibility fragmentation 35 → 22;
  - real exits still detected, 26 / 30;
  - switches unchanged at 80 distinct pairs, mostly grasper ↔ grasper. These are now the dominant val identity error, and neither component targets them.
- The val gain (+1.9) carried over to test (+1.4) at 25 fps, with time parameters in seconds chosen a priori.
  Intraop at 25 fps did not move, so that gap (99 vs 70 IDs) is still open.

### SurgiTrack step 17 — operator-keyed grasper identity (pre-registered 2026-11-03, before any result)

User decision (2026-11-03): target the grasper ↔ grasper confusion with the direction estimator's operator probabilities.
Val only for development and selection; test scored once. Experiment: `experiments/track/TRK16_stitch-operator-grasper/`.

**Training-label fact (design basis):** in **every** training video (9) and val video (2), the grasper intraop IDs map 1:1 to the
operators MSLH / ASRH / MSRH. Each video has exactly one ID per operator, the operator never changes within an ID, and no
intracorp segment has more than one operator. So grasper identity is operator identity: the paper's premise, here as a hard
constraint learned from training. MSRH is rare (5% of training grasper boxes).

**Design input: val diagnosis of the TRK15 pipeline** (val only; scratch script):
- The direction estimator's operator argmax (over MSLH / ASRH / MSRH) is right for **96.5%** of matched GT grasper boxes
  (MSLH 98.2%, ASRH 94.6%, MSRH 74.1%).
- Predicted grasper visibility tracks are 98.5% pure (box-weighted). Their confidence-weighted consensus operator is right for 98.6% of boxes.
- Only **5.2%** of matched GT grasper boxes (150) sit on a non-dominant intraop ID. **The val headroom is therefore small**: the
  switch events counted in step 16 are many but short.
- **Known risk for transfer (disclosed):** the test grasper MSRH operator AP is low for every estimator (23–29 vs val 64–66; step 9).

**Component — S4 operator relabel (`stitch.py st_op`, runs after S1 → S3 → S2; None = off = TRK15):**
- **Units:** predicted grasper tracks (consensus class grasper), either visibility tracks (`st_op_unit=vis`) or intracorp
  segments (`icorp`).
- **Evidence:** the confidence-weighted sum of the rows' operator probabilities over MSLH / ASRH / MSRH, normalised. Margin = top-1 − top-2.
  A unit is *confident* if margin ≥ `st_op`.
- **Labels:** the tracker's grasper intraop labels are mapped one-to-one to operators by Hungarian matching on the boxes of confident
  units (unit label = its rows' majority intraop label). An operator with no label gets a new one.
- **Relabel:** confident units, strongest first (boxes × margin), take their operator's label unless that would put two tracks on
  one ID in the same frame (then they keep theirs). With `unit=vis`, a visibility track that leaves part of its intracorp
  segment behind gets a new intracorp ID (GT never mixes operators within a segment). Non-grasper tracks are untouched.
- **Grid:** `st_op` ∈ {off, 0.2, 0.5, 0.8} × `st_op_unit` ∈ {vis, icorp} → **7 configs** on val.

**Selection rule (fixed now; same as step 16):**
- Base fixed: the TRK15 winner (TRK13 config + bank + S1 3 s same class + S2 30 s).
- Pick max val mean HOTA; ties go to the earlier config ("off" first).
- Adopted only if it beats off (= TRK15 val 66.64, regression check). Test only if adopted, once, at 25 fps → new headline whatever
  its test score.

**Step 17 result (TRK16, 2026-11-03) — new headline, no test leakage.** Scripted (`run_step17.sh`), under 1 min CPU, exit 0,
dataset unchanged. Regression check passed: S4 off reproduces TRK15's val 66.6429 exactly. Details: `TRK16…/notes.md`.

| val (selection) | mean | intraop | intracorp | vis |
|---|---|---|---|---|
| S4 off (= TRK15) | 66.64 | 67.2 | 66.2 | 66.5 |
| **st_op 0.2, unit vis (winner)** | **66.83** | **67.8** | 66.2 | 66.5 |
| st_op 0.5 / 0.8, unit vis | 66.81 / 66.77 | 67.7 / 67.6 | | |
| st_op 0.2 / 0.5 / 0.8, unit icorp | 66.67 / 66.64 / 66.64 | 67.3 / 67.2 / 67.2 | | |

- Val grasper boxes on a non-dominant intraop ID: 150 (5.2%) → 85 (3.0%). As expected from the small headroom, the val margin is small (+0.19).
- **Test, scored once: 58.5 / 48.8 / 61.0** (TRK15 57.0 / 49.0 / 61.0; mean 56.06 vs 55.67).
  - Intraop AssA 48.0 → 50.4, IDF1 69.1 → 72.1. The intraop gain transferred (+1.5), even though test MSRH operator AP is known to be low (MSRH is rare).
  - Intracorp −0.2: the designed split of intracorp segments added IDs (446 → 579), though it was neutral on val. Reported as is.
  - Intraop ID count unchanged (99 → 100): S4 fixes *which* grasper identity a track carries, not the extra IDs at 25 fps.
- Against the paper (FSL 67.3 / 55.2 / 61.6): **87% / 88% / 99%**.

**Generalization check of steps 16–17 (ANA04, 2026-11-03; user question).** Val only.
- **Upstream models (val):** the fixed TRK13 config with the post-processing on every val cache.
  - Stitching S1+S2 helps for all 7 detector/estimator combinations (+0.49 to +2.31 mean HOTA).
  - S4 helps for 6/7 (+0.06 to +0.82; intraop up to +3.0). The exception is DIR03 (−0.01), the estimator known to separate graspers worse (step 9).
- **Plateau (val):** the winners sit on flat regions, not knife-edges.
  - S2: 30 s and 60 s equal (66.64); 10 s is already +0.9.
  - S1: every gap value helps.
  - S4: margins 0.2 / 0.5 / 0.8 give 66.83 / 66.81 / 66.77.
- **Thin val evidence:** **all of the val gain comes from VID30**; VID110 is unchanged by both steps (68.9 / 68.2 / 66.3).
  Selecting on VID110 alone is therefore uninformative (its pick ranks 159/224 on VID30); selecting on VID30 does no harm on VID110 (+0.00).
- *(Withdrawn: a per-video test breakdown was computed here. It is a test diagnostic and is not used; §2.10 item 7.)*
- **Assumptions that limit transfer beyond CholecTrack20:**
  - S1's 3 s comes from this dataset's annotation convention.
  - S2's 30 s reflects cholecystectomy tool-exchange timing.
  - S4 assumes one grasper per operator per video. That holds in 11/11 train/val videos, and is not checked on test, because checking it would use test labels. It needs an operator-labelled estimator.
- **Test reuse:** test has now been scored three times in sequence (TRK13, TRK15, TRK16). Each was a val-fixed candidate adopted regardless of its test
  score, so no candidate was selected by test, but the test set is no longer "untouched".

### SurgiTrack step 18 — detection without retraining: test-time augmentation and detector ensembles (pre-registered 2026-11-03, before any result)

User request (2026-11-03): find ways to raise performance. Under the tightened protocol (§2.10), this step is **val only**, with
no test run. Experiment: `experiments/track/TRK17_det-tta-wbf_valsel/`.

**Design input: val loss decomposition of the TRK16 pipeline** (val only; scratch script):
- **Detection vs association:** DetA 66.4 (DetRe 72.0, DetPr 80.4) and AssA 69.3 / 66.2 / 66.7. Recall is the weak side.
- **Unmatched GT boxes:** 1218 of 7578 (16%) are never matched (IoU ≥ 0.5). Causes:
  - 47% no detection at IoU ≥ 0.5;
  - 15% a detection with conf < 0.1;
  - 29% conf 0.1–0.5;
  - 6% conf 0.5–0.7;
  - 2% confident detections the tracker drops.
- **By class (share matched):** irrigator 31% and specimen bag 63% (together 46% of all misses), clipper and scissors 75%,
  grasper 87%, hook 95%, bipolar 94%.
- Output boxes with no GT match: 427 (specimen bag 156).

**Candidates** (no training; detector outputs at conf ≥ 0.01, each detector at its training resolution):
- **C0 — DET07** (incumbent; CACHE09).
- **C1 — DET07 + test-time augmentation:** Ultralytics `augment=True`, i.e. flips and scales 1 / 0.83 / 0.67.
- **C2 — WBF(DET05, DET07):** weighted boxes fusion of the two best detectors by val tracking (TRK13 R1).
- **C3 — WBF(DET04, DET05, DET06, DET07):** all four detectors trained on corrected labels.

WBF settings are the standard ones, not tuned: per class, IoU 0.55; fused box = confidence-weighted mean; fused conf = mean conf ×
min(#boxes, #models) / #models. Direction features (DIR02) are recomputed on each candidate's boxes.

**Score of a candidate:** the max over the 486-config base grid (§2.9) of val mean HOTA, with the identity bank and the TRK16
post-processing fixed (S1 3 s same class, S2 30 s, S4 0.2 vis). C0 is re-scored the same way, so all candidates are compared like for like.

**Selection:** the max score wins; ties go to C0 (no extra cost), then to the lower candidate number. Output: `TRK17…/selection.json`.
No test run. The test caches for a winner are built, and test scored, only when the user asks for the final evaluation.

**Cost note (not a criterion):** at final evaluation, C1 means about 3× detection time on the 505k test frames. C2/C3 need DET05's
test detections, which are not cached yet.

**Step 18 result (TRK17, 2026-11-03) — negative: DET07 stays.** Val only, no test run. Scripted (`run_step18.sh`), dataset unchanged.
- **First attempt failed (bug, fixed):** stitching can join a visibility track's pieces around another piece of the same tool. With interpolation over
  gaps > 1 frame (here the 5 s grid value at 1 fps), the filled frames then reused that tool's intracorp / intraop ID, and TrackEval
  rejected the file.
  - Fix: `hbgm.outputs` skips any filled frame whose ID is already present in that frame.
  - It is a no-op for every earlier result: all of them passed TrackEval's duplicate check, and a stored TRK13 interp-5 s config re-scores bit-identically.
  - The grids were resumed with the fix, applied to all candidates alike.

| candidate (max over 486 configs, TRK16 post-processing) | val mean | intraop / intracorp / vis | DetA (DetRe / DetPr) | LocA | best new_thresh |
|---|---|---|---|---|---|
| **C0 DET07 (incumbent)** | **66.83** | 67.8 / 66.2 / 66.5 | 66.4 (71.9 / 80.3) | 84.2 | 0.7 |
| C1 DET07 + TTA | 64.92 | 67.8 / 61.2 / 65.9 | 66.0 (73.2 / 78.2) | 84.0 | 0.7 |
| C2 WBF(DET05, DET07) | 64.39 | 66.4 / 62.1 / 64.7 | 64.7 (69.2 / 81.8) | 84.7 | 0.5 |
| C3 WBF(DET04–07) | 64.21 | 66.6 / 61.7 / 64.3 | 65.0 (69.3 / 82.4) | 84.9 | 0.5 |

- C0's best config is the TRK13 config again, and it reproduces TRK16's val 66.83.
- **TTA:** +1.3 recall, −2.1 precision. Its extra and duplicate boxes fragment tracks: intracorp AssA 66.2 → 56.8, intraop IDs 19 → 27.
- **WBF:** better precision and localization, lower recall. Averaging confidences lowers single-model boxes, so fewer tracks are born. Both
  WBF grids chose the lowest new_thresh (0.5, a grid edge) while t_high stays fixed at 0.5. That points to a confidence-calibration
  mismatch with the tracker's thresholds. A recalibrated ensemble would be a new pre-registered variant, and is not pursued here.
- Lesson: any detector change interacts with the tracker's confidence thresholds, which were built around DET07's calibration.

### SurgiTrack step 19 — detector at higher resolution: YOLO11l @ 832 px (pre-registered 2026-11-03, before training)

User decision (2026-11-03): retrain the detector aimed at thin and rare tools. Val only, no test run.
**Motivation (val, step 18 diagnosis):**
- 47% of unmatched GT boxes have no detection at IoU ≥ 0.5.
- Irrigator (thin, long) and specimen bag cause 46% of the misses.
- Higher input resolution is the standard lever for thin objects. DET05 (YOLO11m @ 832) already tracked about as well as DET07 (YOLO11l @ 640) on val (63.95 vs 63.98, TRK13 R1).

**Candidate DET08_yolo11l-832_remap:**
- DET07's recipe (YOLO11l COCO-pretrained, YD2 corrected labels, 60 epochs, patience 15, seed 0, same augmentations), at **imgsz 832**.
- **Batch 16** (user decision, 2026-11-03: "try with batch 16 first"), i.e. DET07's batch, so resolution is the only change.
  832 px at batch 16 ran out of memory once before, with YOLO11m (DET02).
- If it runs out of memory, the run stops (exit 3) and the user is asked; no setting is changed automatically. Batch 8
  (DET05's 832 setting; Ultralytics accumulates gradients to a nominal batch of 64) is the fallback, only on the user's say.
- Ultralytics keeps `best.pt` by val mAP, as for every DET run.

**Scoring (same as step 18):**
- Val cache at 832 px with DIR02 features (CACHE17).
- Score = max over the 486-config base grid of val mean HOTA, with the bank and the TRK16 post-processing fixed.
- Compared with DET07 under the identical protocol: TRK17 C0, 66.83.

**Selection:** DET08 replaces DET07 only if its score is higher (ties → DET07). Experiment: `experiments/track/TRK18_det-832_valsel/`.
No test run. A winner's test detections (505k frames at 832 px) are built only when the user asks for the final evaluation.

**Step 19, attempt 1 (2026-11-03): out of memory.** YOLO11l at 832 px, batch 16, ran out of GPU memory after 13 s (11.2 of 11.6 GiB in use,
+338 MiB requested). Stopped without changing any setting (OOM rule). Folder: `experiments/det/DET08_yolo11l-832-b16_aborted-oom/`.
Waiting for the user's decision. A retry gets a new ID (DET09).

**Step 19, attempt 2 (user decision 2026-11-03: "lets try with batch 8"): DET09_yolo11l-832_remap.** Same pre-registered recipe and
scoring as above, with **batch 8**. Ultralytics accumulates gradients to its nominal batch of 64, so the effective batch per
update equals DET07's. AMP was on in attempt 1 (`amp=True`, check passed), as in every DET run, so it is not a lever here.
Val cache CACHE17 (DET09 @ 832 + DIR02); selection vs DET07 as pre-registered. No test run.

**Step 19 result (TRK18, 2026-11-04) — negative: DET07 stays.** Val only, no test run.
- Attempt 2 was interrupted in epoch 2 when the Claude Code session ended; the user restarted it from scratch, detached
  (the partial run is in `experiments/det/_misc/DET09_interrupted-epoch2/`). The script then finished: exit 0, dataset unchanged.
- **DET09 training:** early-stopped after 38 epochs (best epoch 23), 3.5 h. Val mAP50-95 0.458, mAP50 0.798, P 0.796, R 0.756.
  DET07: 0.462 / 0.791 / 0.793 / 0.776.
- **Val tracking** (max over the 486 base grid, TRK16 post-processing fixed): **DET09 63.56** (65.5 / 61.1 / 64.1, DetA 64.3) vs
  **DET07 66.83** (DetA 66.4). Rejected.
- Higher resolution did not raise recall (0.756 vs 0.776). Together with step 18, retuning detection around DET07 has not paid
  off. Detection-side work would need a different idea (e.g. a training change aimed at irrigator / specimen bag), not resolution or ensembling.

### SurgiTrack step 20 — frame-rate-invariant HBGM: identity decisions on a 1 s keyframe schedule (pre-registered 2026-11-08, before any result)

User decision (2026-11-08): a project goal is a tracker that is **trained/tuned at low frame rate and performs well at high frame rate**.
Start with the design-only part (no new data). Val only, no test run. Experiment: `experiments/track/TRK19_rate-invariant-hbgm_valcheck/`.

**Why HBGM depends on the frame rate (from the code, `hbgm.py`; no new test result used):**
- Already in seconds: Lost → OOCV (`lost_sec` 5 s), interpolation (`interp_sec` 0.8 s), all stitching gaps and windows (`stitch.py`).
- Still counted in frames:
  - Direction-feature EMA 0.9 **per update**, for tracks and bank slot prototypes: memory ≈ 10 updates = 10 s at 1 fps, 0.4 s at 25 fps.
  - A tentative track is confirmed by one more match in the **next frame**: 1 s of evidence at 1 fps, 0.04 s at 25 fps. Consecutive 25 fps
    frames are near-identical, so almost any false detection survives that check.
  - Births, recovery (OOCV / OOB), Eq. 11 OOB marking, bank slot choice and overflow migration run **every frame**. A one-frame miss makes a
    track Lost, which exposes it to Eq. 11 and to slot takeover. With a fixed per-decision error rate, errors per second scale with fps.
- Every threshold was tuned on val at 1 fps, where each of these decisions happens once per second.
- Motivation, disclosed: the 25 fps ID inflation was seen on test (TRK13 / TRK14, step 15). The design below follows from the code and the
  val tuning rate; it uses no test number, and no test diagnostic is computed.

**Component (`hbgm.py`; both off by default, so every earlier result reproduces):**
- **`kf_sec` — keyframe identity decisions** (None = off). Keyframes are frames t ≡ 0 (mod K), K = max(1, round(kf_sec × fps)). The phase is
  fixed by the video's first frame, not by where annotations are. (On test, annotated frames are ≡ 1 mod 25, i.e. one frame after a keyframe;
  this is a protocol fact, and no other phase will be tried on test.)
  - **Every frame (continuity):** first association of Active + Lost tracks; BYTE second association; tentative tracks matched to the
    remaining high-score detections (box and feature update only); Active → Lost when unmatched; Lost → OOCV after `lost_sec`; EMA updates;
    output rows for Active tracks.
  - **Keyframes only (identity decisions):** tentative confirmation (matched at the keyframe → Active, unmatched → removed; between
    keyframes an unmatched tentative track waits); class-consensus switch (off in TRK16); Eq. 11 OOB marking; recovery from OOCV / OOB;
    births and their bank slot choice; bank-guided birth (off); overflow migration.
  - Between keyframes, high-score detections that match no track stay unused. Tentative tracks never update a bank slot prototype.
- **`ema_sec` — EMA per second** (False = off): the EMA factor per matched frame is ema^(1/fps), so `ema` 0.9 is a per-second factor
  (the same 10 s memory as at 1 fps), for track features and slot prototypes.
- **Candidate RI = TRK16's full config + `kf_sec` 1.0 + `ema_sec` True.** There is no new tuned value: 1 s is the val sampling interval at
  which every threshold was tuned.
- At 1 fps, K = 1 and ema^(1/1) = ema, so **RI is identical to the TRK16 tracker on val by construction**. Val therefore cannot measure its
  benefit; it can only check the implementation.

**Checks (val only; fixed now):**
- **C1 regression (gate):** RI on val at 1 fps reproduces TRK16's val mean HOTA 66.8286 exactly, with byte-identical MOT files.
- **C2 frame-repetition check (gate):** "val×25" = every val frame (detections + features) repeated 25 times and played at 25 fps, scored on
  the first copy of each frame. RI on val×25 must be within 0.5 mean HOTA of its 1 fps score (66.83). This exercises the 25 fps code path
  (keyframes, waiting tentative tracks, per-second EMA, frame-based stitching windows). It is **not** a proxy for real 25 fps video:
  repeated frames have no motion and no detector flicker.
- **Report only (val×25, not used for any choice):** the TRK16 tracker without RI, and each switch alone.

**Adoption rule (fixed now):**
- RI is adopted as the pipeline's tracker if C1 and C2 pass. It is adopted on the design argument, because 1 fps val cannot show 25 fps
  behaviour (disclosed).
- No test run in this step. When the user asks for the final evaluation, the pipeline with RI is scored on test **once**, and that is the
  headline whatever its test score. TRK16 and RI are **not** compared on test to pick one, since that would be selection on test.
- If 25 fps train/val video becomes available (Cholec80, §4 next-step 2), RI's switches and `kf_sec` can be measured there in a new
  pre-registered step.

**Step 20 result (TRK19, 2026-11-08) — both gates pass; RI adopted (design-based). Val only, no test run.** Scripted
(`run_step20.sh` → `scripts/rate_check.py`), 33 s CPU, exit 0, dataset unchanged. Details: `TRK19…/notes.md`, `summary.json`.

| val run | tracker fps | mean | intraop / intracorp / vis | #IDs intraop / intracorp / vis |
|---|---|---|---|---|
| TRK16 tracker (re-run) | 1 | 66.8286 | 67.8 / 66.2 / 66.5 | 19 / 82 / 204 |
| **RI** | 1 | **66.8286** | identical (MOT files byte-identical) | 19 / 82 / 204 |
| **RI on val×25** | 25 | **66.8286** (+4e-6) | 67.8 / 66.2 / 66.5 | 19 / 83 / 204 |
| *report only:* TRK16 tracker on val×25 | 25 | 62.63 | 65.2 / 56.9 / 65.8 | 19 / 129 / 217 |
| *report only:* `kf_sec` alone / `ema_sec` alone on val×25 | 25 | 63.40 / 64.87 | 65.3 / 59.0 / 65.9 · 64.3 / 64.0 / 66.3 | 19 / 119 / 213 · 19 / 95 / 211 |

- **C1 pass:** exact reproduction of TRK16's val 66.82862570443979; the code change is a no-op at 1 fps.
- **C2 pass:** RI gives the same result on val×25 as at 1 fps (diff 4e-6; one extra intracorp ID from 25 small EMA steps vs one).
- **Adopted** as the pipeline's tracker for the next final evaluation (`TRK19…/summary.json`: `base_params` + `candidate`). The test headline
  stays TRK16 until the user asks for the final evaluation; then the pipeline with RI is scored once and is the headline whatever its score.
- **Report-only reading (idealised):** with no motion and no flicker at all, the frame-counted tracker already loses 4.2 mean HOTA on val
  just from running at 25 fps (intracorp AssA 66.2 → 49.1, intracorp IDs 82 → 129). Each switch alone recovers part; together, all.
  This shows on val, without test, that the old tracker depends on the frame rate. It does not estimate the real 25 fps gain, because
  real video adds motion and detector flicker, which val×25 lacks.
- **Still unmeasured:** RI's behaviour on real 25 fps video. That needs 25 fps non-test video (Cholec80, §4 next-step 2).

### Step 21 — HBGM priority fixes (2026-11-15, ANA05, synthetic only)

User request: implement the three priority findings from `PAPER_VALIDATION.md` and document them. Input is the repository source plus deterministic synthetic detections/cost matrices. No dataset files, labels, caches, trained models, or TrackEval runs were used.

**Implemented in `scripts/hbgm.py`:**

1. Bank parent changes use `_set_slot()`: allocate new visibility/intracorporeal IDs for an existing track when its intraoperative parent changes. Preserve emitted history. Initial allocation keeps fresh IDs; merging into a Lost holder inherits that holder's complete ID tuple. Apply consistently to overflow migration, class-consensus switches, and recovery conflicts.
2. Expire Lost tracks before building association pools. Age is measured from the last matched frame; exactly `lost_sec` remains eligible, greater age becomes OOCV. Check newly Lost tracks again after matching; expiry runs on every frame, including between keyframes.
3. `_assign()` now maximizes the number of eligible matches, then minimizes their total cost. Eligible edges are finite and strictly below threshold. Affinely normalized costs plus dummy unmatched choices encode this objective; forbidden edges cannot affect the solution. The smaller matrix side becomes rows to avoid a large dummy block.

**Validation:** `python -B scripts/test_hbgm_fixes.py` passes all 15 tests (exit 0). This includes independent exhaustive matching comparisons on 192 seeded matrices; edge/invalid/large-cost cases; timeout boundaries at 1/25 fps; keyframe expiry; bank/class/recovery reparenting; selected stitching; and nested-ID uniqueness across three 200-frame synthetic sequences. Runtime: Python 3.12.3 / NumPy 2.5.4 / SciPy 1.18.1 on CPU, separate from the recorded training environment.

The original `validate_paper_modules.py` suite changes from **7 PASS / 7 FAIL** to **11 PASS / 3 FAIL**, no errors. Remaining failures concern Lost direction-only recovery with/without the bank and exchange evidence from matched detections; those were outside this request. The audit still intentionally exits 1. Evidence and source hashes: `experiments/analysis/ANA05_hbgm-priority-fixes/{before,after}.json`; current root output: `PAPER_VALIDATION_RESULTS.json`.

**Interpretation:** fixes establish the tested correctness contracts; they do not establish higher HOTA. Fresh descendants can increase fragmentation, and cardinality-first assignment can accept more marginal eligible pairs. The detector, estimator, losses, thresholds, and historical outputs are unchanged. New code can alter prior predictions, so old TRK13/TRK16 exact-score assertions are historical; use a new experiment ID and establish a new validation baseline. Dataset assets and external evaluation dependencies are absent in this checkout, so no dataset validation or test evaluation was run. Test remains reserved for a requested final evaluation.

### SurgiTrack step 22 — step 21's HBGM fixes measured on val (pre-registered 2026-11-15, before any dataset result)

User request (2026-11-15): pull the step 21 fixes (commit `deab695`), verify them, run a test. Val only here; test is not scored in
this step (it needs the user's explicit request for the final evaluation, §2.10). Experiment: `experiments/track/TRK20_hbgm-fixes_valcheck/`.

**Reproduced first (no dataset):** in the `surgitrack` env (Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1), `test_hbgm_fixes.py` passes 15/15 and
`validate_paper_modules.py` gives 11 PASS / 3 FAIL, as step 21 reports.

**The three fixes, as separable code changes:**
- **A — assignment:** `_assign` is maximum-cardinality, then minimum-cost, over edges strictly below the gate. Before: Hungarian on all
  finite costs, then pairs ≥ gate dropped (a pair above the gate could displace an eligible one).
- **B — expiry order:** Lost tracks expire at the start of a frame too. Before: only at the end, so a Lost track could be re-matched at
  age lost_sec + 1 frame (6 s at 1 fps).
- **C — hierarchy:** a track whose intraop parent changes (overflow migration, recovery into a taken slot, class switch) gets new
  visibility and intracorp IDs. Before: it kept them, so one lower-level ID could have two parents.

**Fixed configuration:** the adopted pipeline (TRK16 config + step 20's `kf_sec` 1.0 + `ema_sec` True; at 1 fps that equals TRK16), caches
CACHE09 (val). No retuning in this step.

**Runs (val):**
- **OLD** = new source with A, B and C reverted (built by `scripts/verify_fixes.py`). **Gate:** it must reproduce 66.82862570443979
  exactly, which proves the variants are built correctly.
- **NEW** = the pulled code as is. **The step 22 result.**
- Report only: each fix alone on OLD, and NEW with each fix left out (6 runs).
- NEW on val×25 (step 20's C2 check): within 0.5 mean HOTA of NEW at 1 fps.
- Hierarchy count on the emitted val outputs, OLD vs NEW: visibility IDs with > 1 intracorp or intraop parent, intracorp IDs with > 1
  intraop parent. Counted on the tracker's own rows and on the final rows after stitching.

**Decision rule (fixed now):**
- If NEW ≥ OLD on val mean HOTA: the pulled code is the pipeline's tracker; the step 20 rule for the next final evaluation applies to it.
- If NEW < OLD: no automatic choice. The val results (including the per-fix runs) go to the user. Choosing a subset of the fixes, or
  retuning thresholds for the new assignment, would be a new pre-registered val step.
- The per-fix runs are never used to pick fixes inside this step.

**Step 22 result (TRK20, 2026-11-15) — NEW < OLD on val (64.30 vs 66.83): no automatic choice, goes to the user.** Val only, no test
run. Scripted (`run_step22.sh` → `scripts/verify_fixes.py`), 30 s CPU, exit 0, dataset unchanged. Details: `TRK20…/notes.md`, `summary.json`.

| val | fixes | mean | intraop / intracorp / vis | #IDs intraop / intracorp / vis |
|---|---|---|---|---|
| OLD (gate: = TRK16 exactly) | – | 66.83 | 67.8 / 66.2 / 66.5 | 19 / 82 / 204 |
| **NEW (as pulled)** | A B C | **64.30** | 64.1 / 61.3 / 67.5 | 20 / 109 / 223 |
| *only A / only B / only C* | | 66.84 / 63.46 / 66.83 | | |
| *NEW − A / NEW − B / NEW − C* | | 64.30 / 66.84 / 63.46 | | |
| NEW on val×25 | A B C | 64.30 (diff 0.0000) | | |
| *post-hoc diagnostic: NEW with `lost_sec` 6* | A B C | 66.84 (= NEW − B; also on val×25) | 67.8 / 66.3 / 66.5 | 19 / 84 / 204 |

- **Gate passes**, so the variants are built correctly. The synthetic checks reproduce in the `surgitrack` env (15/15; audit 11 / 3).
- **A and C are neutral on val** (+0.02, +0.00). C removes the old tracker's one hierarchy violation on val (an intracorp ID with two
  intraop parents), both in the tracker's rows and in the emitted rows.
- **B accounts for the whole drop, and only through the Lost window.** The old code let a Lost track be re-matched one frame after
  `lost_sec`: **6 s at 1 fps, 5.04 s at 25 fps**. So every val-tuned config ran with an effective 6 s window that test never had.
  B makes it `lost_sec` at every rate. With `lost_sec` 6 the pulled code equals NEW − B exactly; that diagnostic was added after
  the results and is report only.
- **Reading:** B is a correct fix and a frame-rate-consistency fix (the step 20 goal). Its val cost shows that val prefers a longer Lost
  window than the paper's 5 s, not that B is wrong. Shorter windows split intracorp / intraop identities on val (intracorp AssA 66.2 → 52.3)
  and help visibility slightly (+1.0).
- **Disclosure for past results:** TRK13–TRK19 val scores used the 6 s effective window, and their test scores used ~5.04 s. This
  1 fps / 25 fps mismatch is one of the frame-rate dependences step 20 targets, and it was not covered by step 20.
- **Options for the user (not taken here):**
  - adopt all three fixes and keep the paper's 5 s (val 64.30);
  - adopt all three fixes and choose `lost_sec` on val in a new pre-registered step (5 s would then be a paper deviation, disclosed);
  - adopt A + C only (val 66.84, but keeps the rate-dependent window).
- No test run.

### SurgiTrack step 23 — verification of the remaining `PAPER_VALIDATION.md` findings (pre-registered 2026-11-16, before any result)

User request (2026-11-16): verify the other issues in `PAPER_VALIDATION.md` (findings 1, 5, 6 and the module table). Two parts:
(i) each claim checked against the code and the paper text (`surgitrack_repo/surgi_track.pdf`); (ii) the claims that can be measured
without retraining, measured on **val only**. Nothing is adopted in this step and test is not touched. Experiment:
`experiments/track/TRK21_paper-findings_valcheck/`.

**Measured (val, report only):**
- **Finding 1 (direction features in the span of 8 learned vectors):** singular values of the cached DIR02 val features (CACHE09, raw,
  fp16). Descriptive only; alternatives need retraining and are not run.
- **Finding 5a — Lost tracks in direction-only recovery** (`hbgm.py rec_lost`, off by default): the recovery pool becomes Lost + OOCV + OOB.
  A recovered Lost track keeps all three IDs (paper §4.4: Lost is re-activated for all perspectives).
- **Finding 5b — Eq. 11 over all confident detections** (`hbgm.py eq11_all`, off by default): the class-direction check uses every
  detection with conf ≥ `new_thresh` in the frame, matched or not, instead of only the unmatched ones. Keyframes only, as before.
- **5a + 5b together.**
- **Module table — NMS:** DET07 with the paper's NMS IoU 0.3 instead of 0.7 on val (new cache CACHE18, DIR02 features recomputed).
- All at the fixed TRK16 + step 20 config (no retuning), on **two bases**, because the step 22 decision on fix B is still open:
  **NEW** (the current repo code, step 21 fixes A + B + C) and **NEW − B** (fix B reverted by `verify_fixes.py`).
- **Gates:** with both switches off, NEW reproduces TRK20's 64.2970 and NEW − B its 66.8443 exactly.

**Rule (fixed now):** a variant is *recommended* if it raises val mean HOTA on both bases; the user decides adoption, and any adoption
gets its own entry. Fixed-config results cannot show what retuning would give; this is stated with the results. Not measured here
(needs retraining or test data): the attention construction, the BCE loss, the 132-epoch schedule, YOLOv7, and the component evaluation
inputs (`eval_direction_test.py` runs on test, so it is not re-run).

**Step 23 result (TRK21, 2026-11-16).** Val only, no test. Scripted (`run_step23.sh`), exit 0, dataset unchanged. Attempt 1 stopped on a
SyntaxError in `verify_findings.py` before any tracking (the NMS 0.3 cache was already built and was kept); fixed and resumed.
Details: `TRK21…/notes.md`, `summary.json`. Gates pass (switches off = TRK20's NEW 64.2970 and NEW − B 66.8443 exactly).

**(i) Claims checked against code and paper:**

| finding | code | paper text | verdict |
|---|---|---|---|
| 1. Q and V are 8 global learned vectors; only K comes from the image; tokens averaged | `direction_model.py` 31–45: `q`, `v` are `nn.Parameter(8, 256)`, `feat = (softmax(k qᵀ/√d) v).mean(1)` | §4.3.2: Q, K, V "are learned embeddings … from the input images using CNN layers"; V also "independent of the bounding box features" | **confirmed**; the paper is internally ambiguous, but its text puts all three on the image |
| 5a. Lost tracks excluded from direction-only recovery | pool = OOCV + OOB | §4.4.3: recovery against "inactive tracks"; Lost is a non-Active state | **confirmed**; "inactive" is not defined |
| 5b. Eq. 11 only over unmatched detections ≥ `new_thresh` | step 5 uses `cand` | Eq. 11 has no restriction on detection i | **confirmed** |
| 6. Loss is softmax CE, not sigmoid BCE | `train_direction.py` 144 | Eq. 4 softmax; Eq. 5 sigmoid BCE; Table 2 "BCE" | **confirmed** (already §1.8 ambiguity 2) |
| 6. Cost: (1−w)(1−IoU) + w(1−cos)/2 + w_conf(1−conf), w_conf 0 | `_cost` | Eq. 7–10: α, β, γ unspecified; class term 1 − S | **confirmed**; a reparameterisation; the class-probability term is off (w_conf fixed at 0 in §2.9) |
| 6. Weighted average, not vote; no adaptive recovery thresholds | TRK16 `ensemble="wavg"`; thresholds fixed | Table 5 vote and §4.4.2 C described without an algorithm | **confirmed** (already §1.8 addendum; vote tried in TRK12) |
| 6. Component eval on GT boxes | `eval_direction_test.py` 57–60 crops `tool_bbox` | §4.3.1: "Groundtruth and predicted bounding boxes are used at training and testing times respectively" | **confirmed**; our Table 3 match (step 2) holds for GT boxes only. Not re-run (it reads test) |
| 6. val×25 is not a 25 fps proxy | — | — | **confirmed** (stated in step 20 already) |
| Module table: YOLO11l COCO, 640, batch 16, 60 ep; NMS 0.7 | DET07 `args.yaml`; `cache_val.py` (now `--iou`, default 0.7), `cache_dets.py` default 0.7; test cache CACHE12 used 0.7 | §4.2: YOLOv7, CrowdHuman + MOT20, NMS 0.3 | **confirmed** |
| Module table: direction training stopped at 47 / 55 epochs | DIR01 / DIR02 logs (patience 20 on val grasper mAP) | Table 2: 132 epochs | **confirmed** |
| Module table: crops pad 0.5, letterbox; zero padding at borders | `crops.py`, DIR02 config | §4.3.1: "a percentage", zero fill | **confirmed** (padding % unspecified in the paper) |
| Module table: 9 training videos (VID31 excluded) vs 10 | `labels.py` | §5.1 / Table 2: 10/2/8 | **confirmed** (already §2.8) |

**(ii) Measured on val (fixed config; recommended iff val mean HOTA rises on both bases):**

| variant | NEW (64.30) | NEW − B (66.84) | recommended |
|---|---|---|---|
| 5a `rec_lost` | −2.41 | −1.63 | no |
| 5b `eq11_all` | −0.05 | −0.51 | no |
| 5a + 5b | −2.47 | −2.26 | no |
| DET07 at NMS 0.3 (CACHE18) | **+0.15** | **+0.15** | **yes** |

- **Finding 1 on real features:** the DIR02 val features are effectively **3-dimensional** (singular values 1 · 0.62 · 0.41 · 0.0095 · …;
  centred 1 · 0.63 · 0.014 · …). The architecture's bound is 8 (affine 7); training uses about 3. The direction feature therefore carries
  little more than operator / trocar side, which fits its role (operator AP) but leaves no room for instance identity among same-side tools.
  Testing an image-dependent Q / V (the paper's wording) needs retraining; not run.
- **5a / 5b:** both restrictions are real, and widening them lowers val at the tuned thresholds. With `rec_thresh` 1.0 (chosen with
  Lost excluded), direction-only recovery of Lost tracks re-attaches them to the wrong tool. The three remaining FAILs of
  `validate_paper_modules.py` are these two policy choices; val supports the current narrower scope.
- **NMS 0.3:** consistent +0.15 on both bases (fewer duplicate boxes and IDs). Recommended under the rule; adopting it needs a new
  test detection cache at NMS 0.3 at final evaluation.
- **Not testable without retraining or test data:** attention construction, BCE loss, the 132-epoch schedule, YOLOv7, component
  evaluation on predicted boxes (it reads test).

### SurgiTrack step 24 — adopt NMS 0.3; choose `lost_sec` on val with the step 21 fixes (pre-registered 2026-11-16, before any result)

User decisions (2026-11-16): "use `lost_sec` on validation as it achieves higher score and adopt nms 0.3 for the pipeline".
- **Step 22 decision:** all three step 21 fixes (A, B, C) stay in. `lost_sec` is chosen on val instead of fixed at the paper's 5 s.
- **Step 23 decision: NMS 0.3 adopted.** Detector NMS IoU is now a pipeline setting (`paths.DET_NMS_IOU` = 0.3, default of
  `cache_val.py` and `cache_dets.py`). The live val cache is CACHE18. The 25 fps test caches at NMS 0.3 get reserved IDs (CACHE19 test
  detections, CACHE20 test direction features). They are built only when the user asks for the final evaluation; until then a test
  run on the default caches fails, and the NMS 0.7 test caches CACHE12/13 cannot be mixed in by accident.
- `grid_stitch.base()` now reads TRK13's caches from its summary instead of asserting they equal the live ones, so historical
  reproductions keep working.

Val only, no test. Experiment: `experiments/track/TRK22_lost-sec_valsel/`.

**Fixed pipeline:** current `hbgm.py` (fixes A + B + C; step 23 switches off), TRK16 config + step 20 RI, val cache CACHE18.

**Grid:** `lost_sec` ∈ {3, 4, 5, 6, 7, 8, 10, 12, 15, 20} s; nothing else changes. Time is in seconds and, with fix B, means the same
at 1 and 25 fps.

**Rule (fixed now):** the max val mean HOTA wins. Exact ties go to the value closest to the paper's 5 s, then the smaller value.
- Gate: `lost_sec` 5 reproduces TRK21's `NEW__nms0.3` val score (64.4445) exactly.
- Check: the winner on val×25 is within 0.5 of its 1 fps score.
- Report: the full curve (plateau or knife-edge).
- Any value other than 5 s is a disclosed deviation from the paper (§4.4: "a 5-second time-threshold").
- Only `lost_sec` is chosen; the other thresholds were tuned under the old code's effective 6 s window at 1 fps and are not retuned.

**Step 24 result (TRK22, 2026-11-16) — `lost_sec` 7 s selected (val 67.01 vs 64.44 at the paper's 5 s). NMS 0.3 adopted.** Val only, no
test. Scripted (`run_step24.sh` → `scripts/select_lost_sec.py`), exit 0, dataset unchanged. Gate passed (5 s = TRK21 `NEW__nms0.3`
exactly); val×25 equals 1 fps for the winner. Details: `TRK22…/notes.md`, `selection.json`.

| lost_sec (s) | 3 | 4 | 5 (paper) | 6 | **7** | 8 | 10 | 12 | 15 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| val mean | 64.26 | 64.52 | 64.44 | 66.99 | **67.01** | 66.20 | 62.18 | 65.24 | 61.02 | 60.34 |
| VID110 / VID30 | 67.7 / 62.2 | 68.3 / 62.3 | 68.4 / 62.0 | 67.8 / 66.5 | 67.8 / 66.6 | 65.9 / 66.4 | 65.0 / 60.3 | 64.7 / 65.5 | 63.8 / 59.1 | 62.3 / 58.9 |

- **The curve's shape comes from VID30's identity:** a jump between 5 and 6 s, then collapses at 10 s and ≥ 15 s. VID110's identity is flat
  from 5 s; only its visibility falls with longer windows. So the exact value rests on a few long-gap events in one val video. It is a
  6–7 s plateau with a cliff at 5 s; this is disclosed as a transfer risk.
- **New pipeline (val-selected, not yet scored on test; `paths.PIPELINE` → `TRK22…/selection.json`):**
  - DET07 at NMS 0.3 + DIR02;
  - HBGM with the identity bank and the step 21 fixes, at the TRK13 config, with `lost_sec` 7;
  - step 20 RI (`kf_sec` 1, `ema_sec`);
  - stitching S1 3 s + S2 30 s + S4 0.2 vis.
  - Val 67.01 (TRK16: 66.83 with the old code).
- Deviation from the paper: `lost_sec` 7 instead of 5 s (§4.4). NMS 0.3 is the paper's value.
- Final evaluation (only on the user's request): build CACHE19 (25 fps test detections, DET07 at NMS 0.3, 505k frames) and CACHE20 (DIR02
  features), then score `pipeline_params` once. Per step 20's rule, that becomes the headline whatever its score.

### SurgiTrack step 25 — direction estimator with image-dependent Q and V (finding 1) (pre-registered 2026-11-16, before training)

User decision (2026-11-16): set up finding 1 as step 25. Val only, no test. Experiment: `experiments/track/TRK23_dir-image-attn_valsel/`.

**Motivation (step 23, val):**
- In DIR01–04, Q and V are 8 global learned vectors; only K comes from the image. The direction feature is therefore a convex combination
  of 8 fixed vectors. The trained DIR02 features are effectively 3-dimensional.
- Paper §4.3.2 says Q, K and V "are learned embeddings … from the input images using CNN layers. Specifically, we use EfficientNet-b0".

**Candidate DIR05_fsl_pad050_letterbox_wcbal_attnimg:** the DIR02 recipe exactly, with one change.
- Unchanged: pad 0.5, letterbox, batch 32, ≤ 132 epochs, early stop after 20 epochs without val grasper-mAP gain, Adam lr 3e-4, weight
  decay 1e-5, plateau decay, within-class operator weights capped at 10, seed 0, no geometry input, same train/val crops.
- **Change (`direction_model.py attn="image"`):** Q, K and V are 1×1-conv projections (1280 → 256) of the same 7×7 EfficientNet-B0 map
  (49 tokens each). Then A = softmax(K Qᵀ / √d) V (Eq. 2, literally), giving 49 × 256, and the direction feature is the mean over the
  49 rows (256-d). The feature is no longer confined to a fixed 8-vector span. The operator head is unchanged.
- `attn="global"` (default) keeps DIR01–04 loadable and identical.

**Score of an estimator:** the max over the 486-config base grid (§2.9) of val mean HOTA, with everything else held at the current
pipeline (`paths.PIPELINE` = TRK22):
- the step 21 code; the identity bank; S1 3 s + S2 30 s + S4 0.2 vis; RI (`kf_sec` 1, `ema_sec`); `lost_sec` 7;
- DET07 at NMS 0.3.

The grid is needed because a new feature space changes the cosine-distance scale that `w_dir`, `rec_thresh` and `same_dir` act on.
- DIR02 is scored on CACHE18 and DIR05 on CACHE21 (DET07 NMS 0.3 + DIR05 val features).
- **Gate:** DIR02's grid at the TRK13 config reproduces TRK22's 67.0103 exactly.

**Selection (fixed now):**
- DIR05 is adopted only if its score is higher than DIR02's; ties go to DIR02.
- If DIR05 wins, the pipeline becomes DIR05 with its best grid config, everything else fixed.
- If DIR02 wins, the pipeline stays TRK22. The DIR02 grid maximum is reported, but adopting a retuned DIR02 config would be its own step.

**Report only:** val grasper operator mAP at the best epoch (training log); singular-value spectrum of the DIR05 val features.

**Disclosed:**
- One training run per estimator, so seed noise is unmeasured.
- `lost_sec` 7 was chosen with DIR02, a small advantage to the incumbent.
- If DIR05 is adopted, its 25 fps test features get a new cache ID at the final evaluation.

**Launch:** `run_step25.sh` runs train → val cache → both grids in parallel → selection. The user launches it detached from their terminal
with a visible log. On CUDA OOM, `train_direction.py` exits 3 without changing any setting, and the script stops (user asked).

**Step 25 result (TRK23, 2026-11-16) — negative: DIR02 stays, pipeline unchanged (TRK22).** Val only, no test. Launched by the user
(detached), exit 0, dataset unchanged. Details: `TRK23…/notes.md`, `summary.json`, `selection.json`.

| | val mean (max over 486 grid) | intraop / intracorp / vis | best config | val grasper mAP (best epoch) | feature spectrum (centred) |
|---|---|---|---|---|---|
| **DIR02** | **67.01** | 67.8 / 67.1 / 66.1 | the TRK13 config | 86.9 (35 / 55) | 1 · 0.57 · 0.013 · … (≈ 2–3 d) |
| DIR05 (Q, K, V from the image) | 64.82 | 66.9 / 63.2 / 64.3 | w_dir 0.75, match 0.9, rec 0.5 | 86.1 (3 / 23) | 1 · 0.42 · 0.15 · 0.094 · … |

- **Gate passed** (DIR02 grid at the TRK13 config = 67.0103).
- **DIR02's grid maximum is the pipeline's own config.** The TRK13 thresholds remain the val optimum under the step 21 code, NMS 0.3 and
  `lost_sec` 7, so step 22's concern about thresholds tuned under the old code does not change the pipeline.
- **Finding 1 settled on val:** the paper's image-dependent attention gives the high-dimensional features it should, and the grid
  uses them heavily (w_dir 0.75). But association gets worse, mostly intracorp (AssA 67.7 → 60.3). DIR05 peaks at epoch 3 and
  overfits early.
  - Here the low-dimensional operator/side code is the more useful re-ID cue. Same-class tools are told apart by operator, which
    step 17 already exploits.
- Caveats: one training run per estimator. Regularised DIR05 variants were not tried, to avoid searching val until one wins.

### SurgiTrack step 26 — final test evaluation of the TRK22 pipeline (user request 2026-11-16, fixed before any test result)

User request (2026-11-16): "lets do the final test". This ends the development cycle of steps 20–25 (§2.10: test once per cycle, on request).

**Pipeline scored (fixed, val-selected; `paths.PIPELINE` → `TRK22…/selection.json` `pipeline_params`):**
- DET07 at NMS 0.3 + DIR02;
- HBGM with the identity bank and the step 21 fixes (A, B, C), at the TRK13 thresholds, with `lost_sec` 7;
- step 20 RI (`kf_sec` 1, `ema_sec`);
- stitching S1 3 s + S2 30 s + S4 0.2 vis.
- Val 67.0103.

**Procedure (`TRK22…/run_step26_final.sh`, launched by the user, detached):**
1. Build CACHE19: DET07 over every frame of the 8 test mp4s at 25 fps, NMS 0.3, conf 0.01, the same command as CACHE12 except `--iou`.
2. Build CACHE20: DIR02 features for CACHE19's detections, OOB frames dropped as for CACHE13.
3. `score_final_test.py`:
   - first re-runs val with `pipeline_params` and requires 67.0103 exactly (the code is unchanged since selection);
   - then scores test **once** at 25 fps on the 1-in-25 annotated frames, into `TRK22…/final_test/`;
   - refuses a second run.

**Reporting rule (fixed now):**
- The result is the **new headline whatever its score** (step 20 rule). TRK16 and TRK22 are not compared on test to pick one.
- Reported: combined test HOTA / DetA / AssA / IDF1 per perspective and #IDs, as for TRK13–16. No per-video, per-class or error
  breakdowns (§2.10).
- Deviations from the paper to disclose with it:
  - `lost_sec` 7 s instead of 5 s, and NMS 0.3 is the paper's value;
  - YOLO11l instead of YOLOv7; 9 training videos (VID31 excluded);
  - the repository extensions: identity bank, S1–S4, RI keyframes, the step 21 assignment policy.

**Step 26 result (2026-11-16) — final test evaluation: new headline 60.2 / 54.7 / 60.3 (TRK22, test scored once).** Launched by the user
(detached, `run_step26_final.sh`): CACHE19 33 min, CACHE20 6 min, scoring 22 s; exit 0; dataset unchanged. All cache checks passed, and
the val gate reproduced 67.0103 exactly. Result in `TRK22…/selection.json` (`test`) and `TRK22…/final_test/`.

| test, 25 fps, class-agnostic | intraoperative | intracorporeal | visibility | mean | #IDs (GT 70 / 247 / 916) |
|---|---|---|---|---|---|
| **TRK22 (new headline)** | **60.2** (DetA 68.4, AssA 53.0, IDF1 74.8) | **54.7** (68.4, 43.7, 62.2) | **60.3** (68.4, 53.3, 70.2) | **58.40** | 72 / 289 / 642 |
| TRK16 (previous headline) | 58.5 | 48.8 | 61.0 | 56.06 | 100 / 579 / — |
| Paper SurgiTrack FSL | 67.3 | 55.2 | 61.6 | 61.37 | 72 / — / — |
| **TRK22 as % of FSL** | 89% | 99% | 98% | 95% | |

- Reported as pre-registered: the headline whatever its score, with combined metrics only (no per-video or per-class breakdowns).
- **Changes since TRK16** (all val-selected; their separate test effects are not measured and will not be):
  - step 20: frame-rate-invariant keyframe decisions + per-second EMA;
  - step 21: hierarchy / expiry / assignment fixes;
  - step 24: `lost_sec` 7 s and NMS 0.3.
  - Step 25 (DIR05) was rejected, so DIR02 stays.
- **The intraoperative identity count now matches the paper:** 72 IDs (GT 70), the same as SurgiTrack FSL's 72; TRK16 had 100.
  Intracorporeal IDs went 579 → 289 (GT 247).
- **Visibility is slightly lower** (61.0 → 60.3), with 642 visibility IDs vs 916 GT. That is consistent with the val finding that a longer
  Lost window keeps visibility tracks alive through real out-of-view exits.
- **Disclosures:**
  - `lost_sec` 7 s instead of the paper's 5 s, chosen on val (the exact value rests on a few VID30 events);
  - YOLO11l instead of YOLOv7; 9 training videos (VID31 excluded);
  - repository extensions: identity bank, S1–S4 stitching, RI keyframes, the step 21 assignment policy.
  - **Test reuse:** test has now been scored four times in sequence (TRK13, TRK15, TRK16, TRK22). Each was a val-fixed candidate adopted
    regardless of its test score, but the test set is not "untouched".

### SurgiTrack step 27 — EXPERIMENT_PLAN v2, Phase A: association-only components (pre-registered 2026-11-23, before any result)

User request (2026-11-23): check `writing/EXPERIMENT_PLAN.md` against the project, fix it where needed, run its experiments, and keep
the log updated. The review found v1 written for an empty repository, so it was revised to **v2**. The original is kept unchanged as
`writing/EXPERIMENT_PLAN_v1_original.md`; plan v2 §17 lists every change. The main corrections:
- Phases 0–2 are already done: S0 = TRK22.
- Val is 1 fps only, so decisions are made at 1 fps.
- Test runs happen only on request, with no breakdowns (§2.10).
- Challenge flags are per box, and val has almost no reflection, blur or fouled lens.
- A4 is already in S0; A2 and A5 are reduced to their new parts.

Val only, no test. Experiment: `experiments/track/TRK24_planA_assoc_valsel/`. Runner: `scripts/plan_phaseA.py`; registry:
`experiments/plan_registry.jsonl`.

**New evaluation tool (plan P0.6): `scripts/subset_eval.py`.**
- A frame belongs to a challenge subset when any GT box in it carries the flag. Metrics are TrackEval on GT and tracker rows filtered to those frames.
- Check: the all-frames filter reproduces the full-set metrics of the S0 val run exactly (all 8 metrics × 3 perspectives). **PASS.**
- Val subset sizes (frames): clean 795, any-adverse 3635, visual 185, crowded 594, occlusion 2485, bleeding 2496, smoke 145,
  blur 8, trocar view 12, reflection 1, fouled lens 32.
- crowded ⊂ occlusion on val, so crowded ∪ occlusion = occlusion. smoke ∪ reflection ∪ blur = 154 frames, 94% smoke.

**Parent:** S0 = TRK22 `pipeline_params` on CACHE18. Gate: it must reproduce val 67.0103 before each experiment. Acceptance is greedy and
sequential (A1 → A2 → A3 → A5a); each experiment's parent is the stack accepted so far.

**Acceptance rule (plan v2 §4, fixed now):**
- Sweep winner = the best target metric among the configs that pass every guard. Ties go to the config closest to S0.
- ACCEPT if: target ≥ +0.5 (IDSW targets: ≥ 5% fewer intraop IDSW); mHOTA not lower; no perspective HOTA down > 1.0;
  clean-subset mHOTA down ≤ 1.0. Online components must also be causal.
- NEUTRAL if 0 < gain < bar with no violation. Otherwise REJECT.
- Also reported: Δ per val video, and the effect on S0_on (S0 with stitching and interpolation off).

**Experiments, grids and targets:**
- **A1 CMC** (online).
  - Estimation: a 4-DoF similarity between consecutive val sequence frames at 0.5× resolution. The cached detections (conf ≥ 0.1) and pixels with HSV V > 0.95 are masked.
  - Use: each frame's warp moves the stored box of every Active, Lost and Tentative track before association. Lost boxes accumulate warps; a warp is the identity on val×25 repeats.
  - Grid: sparse (GFTT + LK + RANSAC) with identity fallback when the inlier ratio < τ, τ ∈ {0.3, 0.5}; ECC (Euclidean, masked), with identity fallback on non-convergence.
  - Target: mean AssA over visibility and intraoperative.
  - Cache: the warps go to CACHE22 (val; reads the val PNGs read-only, dataset snapshot before and after).
- **A2 low-score association** (online). S0 already has the BYTE pass. New: an operator veto plus the threshold sweep.
  - Track operator = argmax of the summed `op_prob` over its matched detections.
  - Veto rule: a pass-2 match is vetoed when the detection's top hand operator has p > 0.7 and differs from the track's hand operator. Null is exempt.
  - Grid: τ_h ∈ {0.5, 0.6} × τ_l ∈ {0.1, 0.2, 0.3}, veto on.
  - Target: DetA (mean of the 3 perspectives) on smoke ∪ reflection ∪ blur (154 frames).
  - Watch: crowded-subset DetA and precision.
- **A3 confidence-gated embedding update** (online).
  - Gate: α_t = α_f + (1 − α_f)(1 − (s − σ)/(1 − σ)) for s > σ. No update when s ≤ σ, or when the box has IoU > 0.5 with another detection of the frame (conf ≥ τ_l).
  - α is per second (S0's `ema_sec`). The gate applies to the track feature and to its bank-slot prototype.
  - Grid: α_f ∈ {0.9, 0.95} × σ ∈ {0.4, 0.6}.
  - Target: intraop IDSW, ≥ 5% fewer. Co-target: AssA on crowded ∪ occlusion.
- **A4: n/a, already in S0.** The identity bank holds the per-class caps from train labels; S4 holds the grasper operator slots.
- **A5a GSI** (offline). Replaces S0's linear interpolation.
  - Method: linear fill of gaps ≤ G, then Gaussian-process smoothing of x, y, w, h (fixed RBF; StrongSORT's τ = 10 and length scale clip(τ·log(τ³/n), 1/τ, τ²)).
  - Frame-rate handling: the length scale is computed with n = the track's 25 fps-equivalent length and converted back to the sequence rate.
  - Grid: G ∈ {0.4, 1, 2} s.
  - Target: mean of the intracorporeal and intraoperative AssA.

**Assumptions:**
- A1 is a similarity (4-DoF), not a full affine, as in BoT-SORT's sparse GMC.
- The A2 veto uses the cached DIR02 `op_prob`.
- The A3 gate also covers the bank-slot prototypes, because the bank is our extension and the plan's "embedding" maps to both.
- A5a's rate conversion is our design.

None of the four changes an S0 default, so with every switch off the code must reproduce 67.0103 and the 15 unit tests must still pass.

**Step 27 result (TRK24, 2026-11-23): all four Phase A components rejected on val, so SA = S0 and the pipeline is unchanged.**
- Val only, no test. Scripted (`plan_phaseA.py`, 5.5 min CPU). The run was repeated after a registry-only fix (a key collision in the per-perspective subset fields) and was identical.
- Gate: S0 reproduced 67.0103 exactly. With all switches off, the new code is bit-identical to S0 on val and val×25. Unit tests 15/15 pass.
- CMC cache CACHE22 built in 2.4 min. Dataset unchanged.

| Exp | Target: parent → sweep winner | Best val mHOTA (S0 67.010) | Decision |
|---|---|---|---|
| A1 CMC | AssA vis+intraop 67.63 → 67.54 (sparse τ 0.3) | 66.96 (sparse τ 0.5); τ 0.3 66.66; ECC 66.20 | reject (mHOTA guard fails for all) |
| A2 τ sweep + operator veto | DetA smoke∪refl∪blur 71.22 → 71.22 | 67.01 (τ_h 0.5, τ_l 0.1 = S0 + veto, +0.001); τ_h 0.6: 66.30–66.46 | reject (no target gain) |
| A3 gated update | intraop IDSW 114 → 114 | 66.27 (intracorp −2.1 to −2.6) | reject (guards fail, no IDSW gain) |
| A4 SSC | — | — | n/a (identity bank + S4 in S0) |
| A5a GSI | AssA intracorp+intraop 68.52 → 68.52 (G 0.4 s) | 67.01 (G 0.4 s, +0.000); G 1 s 66.16; G 2 s 65.45 (clean −2.0 / −3.5) | reject (no target gain) |

- **A1: the warps are correct, but CMC does not help at 1 fps.**
  - Correctness: on 150 random frame pairs per video, the forward warp lowers the photometric error and the inverse warp raises it. ECC beats identity on 86–89% of pairs.
  - Why it fails: the warp aligns the tissue, not the tools. At 1 fps the tools pivot about the trocar and move relative to the background, so moving their stored boxes with the background hurts.
  - The online line (S0_on 64.73) also drops, to 64.35.
- **A2.** The operator veto is a no-op at S0's thresholds. S0's never-tuned BYTE thresholds (0.5 / 0.1) are the val optimum of this grid.
- **A3.** Freezing features on low-confidence or overlapping detections hurts intracorp association most. Intraop IDSW does not fall.
- **A5a.** At 1 fps, GSI's smoothing collapses to the identity: the length scale is ≤ 1 frame for tracks ≥ 4 s. Only the gap fill acts, and filling 1–2 s gaps adds wrong boxes. Its 25 fps behaviour is unmeasured.
- **What 1 fps val cannot show:** whether A1 (CMC between 40 ms frames) and A5a's smoothing (on 25 fps tracks) would help at 25 fps. Both mechanisms are rate-dependent, and the decision rule is val at 1 fps. They stay rejected, and are candidates again only with 25 fps non-test video (Cholec80).
- Next in the queue: A5b AFLink (a learned, appearance-free tracklet linker trained on train GT tracklets), then Phase B. Phase B is GPU work, user-launched, and the budget is not set yet.

### SurgiTrack step 28 — plan A5b: learned appearance-free linker for long intracorp gaps (pre-registered 2026-11-23, before any result)

**Why it is re-scoped from v1's "AFLink".** S0's S2 already re-joins consecutive intracorp segments inside one intraop ID when the gap is
≤ 30 s, unless an exchange is evidenced. Counting consecutive visibility tracks inside one intraop ID in the GT gives:

| gap | train: same / different intracorp | val: same / different |
|---|---|---|
| ≤ 30 s | 440 / 33 (28 of the 33 in VID02 + VID23) | 129 / 1 |
| > 30 s | 115 / 78 | 32 / 31 |

So inside S2's window the answer is nearly always "re-join". A learned veto there would have 33 negatives to learn from and 1 to be
measured on. The decision that S2 never makes, and val can measure, is the **long gap**: does a tool that was out of view > 30 s come
back as the same intracorp identity (it stayed in the body), or was it withdrawn? A5b learns exactly that decision. v1's other AFLink
elements are kept: appearance-free, trained on train GT tracklets, hard gates on class and operator, and an entry-border feature.

**Model (fit on train only, no val involvement):**
- Logistic regression on standardised features of the junction between a segment's end and the next segment's start, both inside one intraop ID:
  - exit and entry box (centre, w, h; normalised);
  - each box's distance to the nearest image border, with a one-hot of which border, plus a "same border" flag;
  - velocity over the last 3 s before the exit and the first 3 s after the entry;
  - log gap in seconds;
  - class one-hot.
- Times are in seconds, so the features are rate-invariant.
- Training pairs: train GT, consecutive visibility tracks inside one intraop ID with gap > 30 s (115 positive / 78 negative).
- L2 strength C ∈ {0.01, 0.1, 1, 10}, chosen by leave-one-video-out log loss on train. LOVO AUC is reported. The final model is refit on all train pairs.

**Use:** a new stitching step S5 (`st_link`) after S2 and before S4.
- Inside each intraop ID, consecutive intracorp segments with gap > `st_icorp` are re-joined when the linker probability ≥ `st_link`.
- Hard gate: not re-joined when both segments' operator evidence is confident (top-1 − top-2 ≥ 0.2, the S4 margin) and points to different hands.
- The linker uses `link(…, "icorp")`, so the hierarchy and frame collisions are handled as in S2.

**Grid:** `st_link` ∈ {0.5, 0.7, 0.9}. Target: mean of intracorp and intraop AssA. Rule: plan v2 §4 (the A5a rule).
- Parent: SA = S0 (TRK22 `pipeline_params`).
- Offline line only.
- Experiment: `experiments/track/TRK25_planA5b_linker_valsel/`.

**Step 28 result (TRK25, 2026-11-23): A5b is NEUTRAL (target +0.13, bar +0.5); not stacked, so SA = S0.**
- Val only, no test. Gate exact; unit tests pass; dataset unchanged.
- Linker: C 0.1 chosen by leave-one-video-out on train (log loss 0.351 vs base rate 0.675, AUC 0.917).
- Val, `st_link` 0.7 (winner): target 68.521 → 68.650; mHOTA 67.010 → 67.052; intracorp IDs 76 → 72 (GT 50).
  `st_link` 0.5 is almost the same (68.648); 0.9 changes nothing.
- Why so small: only 6 of the 47 predicted long-gap junctions on val (operator gate passed) score ≥ 0.5, although the GT split of such
  junctions on val is 32 / 31. A linker fitted on clean GT junctions is too conservative on the tracker's segment ends.
- Per plan v2 §4, NEUTRAL components are revisited together at FINAL (§13.1).
- **Phase A exit:** SA = S0 (TRK22), tag `stack-SA` on the step 28 commit. A1, A2, A3 and A5a are rejected, A4 is n/a, A5b is neutral. No test
  run: §2.3, test only on request.

### SurgiTrack step 29 — plan C2: long-term memory gallery for re-entry (pre-registered 2026-11-23, before any result)

Phase B (GPU retraining) waits for the user's GPU budget (plan v2 §0). Per the plan's queue rule, the next experiment that does not depend
on it runs now: C2 (CPU, val-decidable).
- Parent: SA = S0. If a Phase B component is accepted later, C2 is re-checked on the new parent; that costs ~1 min.
- C1a/C1b are skipped (blocked: they need 25 fps non-test video).

**What C2 changes.** In S0, the direction-only recovery of inactive (OOCV/OOB) tracks (step 6) uses each track's single EMA feature.
C2 replaces that with a gallery and adds an operator gate:
- **Gallery:** each track keeps the features of its K highest-confidence matched detections. A detection qualifies with conf ≥ `t_high` and no IoU > 0.5 overlap with another detection of the frame; this is A3's overlap rule, with σ = `t_high`.
- **Recovery cost:** cosine distance = 1 − (max, or mean of the top 3) similarity between the detection and the gallery. A track with an empty gallery falls back to its EMA feature.
- **Operator gate** (plan: "compatible class and operator"): a recovery pair is forbidden when the track's summed-operator argmax is a hand and the detection's top hand operator has p > 0.7 and differs. This is A2's veto rule.
- Unchanged: the first association, Eq. 11, the bank slot choice and stitching.

**Grid:** K ∈ {5, 10, 20} × similarity ∈ {max, top-3 mean}.
- Target: intraop IDSW, ≥ 5% fewer. Co-target: intraop AssA.
- Rule: plan v2 §4. Online.
- Experiment: `experiments/track/TRK26_planC2_gallery_valsel/`.

**Step 29 result (TRK26, 2026-11-23): C2 is NEUTRAL (intraop IDSW 114 → 113, −0.9%, bar 5%; mHOTA +0.15); not stacked, so SA = S0.**
- Val only; gate exact; unit tests pass.
- All six K / similarity configs are identical (67.160): the gallery never changes a recovery assignment. DIR02's features are effectively
  3-d (TRK21), and `rec_thresh` 1.0 admits every same-class pair.
- Diagnostic (val, not in the grid): the operator gate alone, with an empty gallery, gives 67.162 and IDSW 111 (−2.6%). So the operator
  gate in recovery is the active ingredient.
- Kept for the FINAL revisit of neutral components (§13.1): the recovery operator gate (+0.15) and A5b (+0.04).
- **Queue state:** Phase A is done (SA = S0); C2 is neutral. Next: Phase B (B1 augmentation, B2 SupCon, B3 gradual freezing), which needs GPU
  runs launched by the user and a GPU budget. C1a/C1b are blocked (no 25 fps non-test video). C3 needs SAM-family weights (a download).

### SurgiTrack step 30 — plan Phase B (training-side robustness) in three user-launched segments (pre-registered 2026-11-23, before any Phase B result)

**User decisions (2026-11-23):**
- Keep the no-breakdown rule (§2.10).
- Phase B's ~26 GPU-h is split into three segments, which the user runs in flexible ~10 h slots.
- Work stays on branch `plan-v2`, unmerged.

No test is run anywhere in Phase B.

**Order (deviation from the plan, disclosed):** B2 → B3 → B1 instead of B1 → B2 → B3. This lets the 1-seed B1 screens share segments
with the short direction-head runs. Greedy acceptance still applies: each decision's parent is the stack accepted so far, and B1e is
judged on top of the accepted estimator. The final leave-one-out ablation (§13.3) checks order effects.

**Segments** (`experiments/track/TRK27_planB_valsel/run_step30_seg{1,2,3}.sh`, helpers in `common.sh`). Each is resumable: finished runs,
caches, evaluations and decisions are skipped, and an interrupted training run resumes from its last checkpoint. GPU estimates
use DET07 (2.9 h) and DIR02 (0.7 h):

| Segment | GPU work | Estimate | Decisions at its end |
|---|---|---|---|
| 1 | DIR06 (B2 λ 0.1, s0), DIR07 (λ 0.5, s0) → λ → DIR08/09 (s1, s2); DET10 (B1a smoke), DET11 (B1b specular); 6 val caches | ~8.9 h | λ, B2, B1a, B1b |
| 2 | DIR10–12 (B3 GFz, s0–2; + SupCon λ if B2 is accepted); DET12 (B1c blur), DET13 (B1d fouling); 5 val caches | ~8.2 h | B3, B1c, B1d |
| 3 | DET14–16 (B1e = passing kinds + YD5 balanced sampling, s0–2); 3 val caches | ~9.8 h + ~1 h CPU-only grid tail | B1e |

**Recipes** (one change each against the incumbent):
- DIR runs: DIR02's recipe (`config.json`).
- DET runs: DET07's recipe (YOLO11l, 640, batch 16, 60 epochs, patience 15, YD2).
- Seeds 0, 1, 2. The incumbents DIR02 and DET07 are single seed-0 runs.

**Components:**
- **B1 degradations** (`degrade_aug.py`, procedural; LSD3K masks unavailable):
  - Each kind is applied with p 0.25, inserted just before Ultralytics' Format, and restricted to the endoscope field of view (the black border and the mosaic padding stay untouched).
  - smoke: diffusion plume near a tool or ambient haze, α 0.2–0.7;
  - specular: 1–6 saturated ellipses, 60% placed on tool boxes;
  - blur: linear 5–25 px (70%) or defocus radius 2–6 (30%);
  - fouling: blurred tinted blobs α 0.2–0.6, 3–15 droplets/smears, contrast × 0.7–0.95.
  - Previews: `aug_preview.png`; the training-batch check was done on a smoke run, since deleted.
- **YD5** (`build_yd5.py`): train frames are repeated ×3 when a box is flagged reflection or blurred, ×2 for smoke or fouled lens (187 and 1136 frames; 14231 → 15741 images).
- **B2 SupCon** (`train_direction.py --supcon λ`, τ 0.07):
  - Positives: the same (video, intraop track).
  - Excluded: cross-video pairs with the same class and operator, which would otherwise teach video identity.
  - Negatives: all other pairs. Applied on the direction feature, in random batches of 32.
- **B3 GFz** (`--gfz`; Davila et al. 2025, Algorithm 1, block-wise; the schedule was read from the arXiv HTML, and the authors' code was not consulted):
  - 3 epochs of linear probing;
  - then all layers unfreeze, with per-tensor learning rate = base × RGN / max RGN (auto-RGN);
  - after each epoch, the EfficientNet block (features[0..8]) with the lowest mean RGN is frozen, including its BN statistics, keeping ≥ 1 block trainable;
  - DIR02's plateau rule acts on the base LR; early stopping and checkpoint selection are unchanged.
  - Assumptions: block = EfficientNet stage; RGN = epoch-mean ‖g‖ / ‖w‖; BN frozen with the block. The paper's 50 epochs / patience 5 are not used, so DIR02's settings are kept (one change).

**Evaluation** (`plan_phaseB.py`; parent = `decisions/stack.json`, initially SA = S0):
- Each candidate gets a val cache with NMS 0.3.
- Tracking at the stack's params, with subsets.
- Detector mAP50 per subset (`det_subset_ap.py`; check: DET07 val all 80.46, smoke 80.88, clean 80.64).
- For multi-seed components, the 486-config base grid and the tracking at its maximum.

**Rules (fixed now):**
- **λ:** the higher val intracorp AssA at the stack's params, seed 0. Ties → 0.1.
- **B2 (3 seeds):** seed means must pass plan §4 both at the parent's params and at each seed's grid max.
  - Target: intracorp AssA ≥ +0.5.
  - Guards: mHOTA not lower; no perspective down > 1.0; clean mHOTA down ≤ 1.0.
  - If accepted, the stack takes the seed-0 estimator and its grid-max config.
- **B3 (3 seeds):** as B2, with target mHOTA ≥ +0.5. Also, the seed-mean val grasper mAP must not fall below the parent estimator's (DIR02 86.9).
- **B1a screen:** smoke-subset mAP50 ≥ +0.5 and clean mAP50 ≥ −1.0.
- **B1b–d screens ("no harm"; their own subsets have 1 / 8 / 32 val frames):** mAP50 (all) ≥ −0.5 and clean mAP50 ≥ −1.0.
- **B1e:** the kinds that passed + YD5; YD5 alone if none passed.
  - Decided on seed means at each seed's grid max: target aHOTA (visual subset) ≥ +0.5, plan §4 guards, and clean mAP50 ≥ −1.0.
  - If accepted, the stack takes the seed-0 detector and its grid-max config.
- **NEUTRAL** = 0 < gain < bar with no violation. **REJECT** otherwise.
- After segment 3, the result is the val-selected SB. Test only on request, combined numbers only.

**Checks before launch** (smoke runs on 400 crops or 1% of the train set; their folders are deleted):
- SupCon, GFz and resume all train. Resume restores the frozen-block set.
- Ultralytics resume continues from epoch 2.
- The degradations appear in the training batches; Ultralytics' padding is left untouched.
- An end-to-end dry run of `plan_phaseB.py` (init / eval / grid / lambda / decide / get) on existing caches, in a scratch folder.

**Step 30 launch log (2026-11-23):**
- **Duplicate launch, discarded.** Segment 1 was started twice, at 02:45:29 and 02:46:12, so two copies trained DIR06 into the same folder: `train.log` interleaved and `metrics.csv` truncated.
  - Claude's attempt to stop them was refused by the permission system, so the user stopped both copies.
  - The mixed DIR06 folder was set aside as `experiments/dir/_aborted_2026-11-23_DIR06_duplicate-launch`. It has no results and is not used.
  - Unaffected: `decisions/stack.json` and the dataset snapshot `dataset_before_trk27_seg1.tsv`, both written once by the first copy before the second started.
  - Fix: `common.sh` now holds an exclusive lock (`TRK27…/.segment.lock`), and a second copy logs "REFUSED" and exits (commit `0b58e56`).
  - The first two `[seg1]` start blocks in `status.log` belong to the discarded launch.
- **Relaunch at 02:51:20:** a single copy, lock held. DIR06 started fresh, with no checkpoint resumed. Epoch 1 took 53 s at 1.47 GB, and its loss (0.8444) and val grasper mAP (83.5) are identical to the discarded copy's epoch 1, so the seeded run reproduces.

**Step 30, segment 1 result (2026-11-23, 02:51 → 09:58, 7.1 h; 6.96 GPU-h of training): B2 rejected; B1a screen fail; B1b screen pass. SB is still S0.**
Val only, no test. Dataset unchanged. The decisions were made by `plan_phaseB.py` exactly as pre-registered.

| Run | Val grasper mAP | Val mHOTA at S0 params | Grid max (config) |
|---|---|---|---|
| S0 (DIR02, DET07) | 86.9 | 67.01 | 67.01 (S0) |
| DIR06 SupCon λ 0.1, s0 | 86.6 | 62.48 (intracorp AssA 46.9 vs 67.7) | 63.69 (w_dir 0.75, match 0.6, new 0.6) |
| DIR07 SupCon λ 0.5, s0 | 87.6 | 61.70 (intracorp AssA 42.4) | — (λ 0.1 chosen) |
| DIR08 λ 0.1, s1 | 85.5 | 63.69 | 65.19 |
| DIR09 λ 0.1, s2 | 87.6 | 59.53 | 64.13 |
| DET10 smoke aug (B1a) | — | 64.36 | — (screen) |
| DET11 specular aug (B1b) | — | 64.25 | — (screen) |

- **B2 is rejected at both evaluation points.**
  - At S0's params: seed-mean intracorp AssA 67.74 → 46.62, mHOTA −5.11.
  - At each seed's grid max: AssA 67.74 → 55.21, mHOTA −2.67, intracorp HOTA −6.49.
  - Seeds vary widely (intracorp AssA 38–55 at S0 params), while val grasper operator mAP is unchanged (85.5–87.6 vs 86.9).
  - Reading: contrasting intraop track identities reshapes the direction feature away from the low-dimensional operator/side code that intracorp association, Eq. 11 and S2 rely on (TRK21, TRK23). DIR02 stays.
- **The B1 screens follow the pre-registered rule, which uses class-wise mAP50 on the subset frames.**
  - B1a (DET10): smoke mAP50 −3.66 → fail.
  - B1b (DET11): mAP50 (all) +0.21, clean +5.21 → pass, so specular joins B1e.
  - Ultralytics' own val mAP50 is normal for both: 0.805 and 0.794 vs DET07 0.791.
- **Caveat: class-wise subset mAP50 is unstable.** A class with one or two GT boxes in a subset decides it.
  - Smoke: the clipper (c4) scores 0.0 for DET07 and DET10 but 99.5 for DET11, and this single box moves the 6-class mean by ~16.6.
  - Clean: scissors and irrigator swing by 25–33 points.
  - Class-agnostic AP50 is stable (smoke 94.82 / 94.93 / 95.41; clean 96.49 / 96.97 / 96.41; all 91.99 / 92.82 / 92.23) and gives **the same verdicts**: B1a smoke +0.11 fails the +0.5 bar; B1b all +0.24 and clean −0.08 pass.
  - The user then switched the subset criteria to class-agnostic AP50 for the segment 2 screens (B1c, B1d) and B1e's clean guard. See "Step 30 screen-metric amendment" below.
- **Detector changes perturb VID30's identity.**
  - At S0's thresholds, DET10 and DET11 lose ~2.7 mHOTA, all on VID30 (62.5 / 62.0 vs 66.6); VID110 is flat (67.4 / 68.0 vs 67.8), and so is DetA (66.4 / 65.4 vs 66.5).
  - The loss is intracorp HOTA (62.2 / 61.6 vs 67.1): the few long-gap VID30 events behind the `lost_sec` cliff (step 24).
  - B1e is judged at grid max, but `lost_sec` is not in the grid. Its intracorp guard (−1.0) is therefore exposed to this VID30 noise.

**Step 30 screen-metric amendment (user decision, 2026-11-23, after segment 1 and before any B1c / B1d / B1e result):**
- **Change.** The detector *subset* criteria now use **class-agnostic AP50**:
  - B1a's smoke criterion;
  - every screen's clean criterion;
  - B1e's clean guard.

  The overall criterion keeps class-wise mAP50. All bars are unchanged.
- **Decision.** Made by the user on 2026-11-23 ("ok, lets make the change to class agnostic and see how it performs"), after Claude's
  explanation of the segment 1 subset numbers.
- **Reason: class-wise mAP50 on a small subset is decided by a few boxes.** Class-wise mAP50 is the unweighted mean of the per-class
  APs, so every class has the same vote however many GT boxes it has in the subset. On val's small subsets, some classes have almost none:

  | Subset | GT boxes per class |
  |---|---|
  | clean (795) | hook 565, grasper 148, specimen bag 59, clipper 13, irrigator 7, scissors 3 |
  | smoke (217) | hook 104, grasper 83, bipolar 17, specimen bag 9, irrigator 3, clipper 1 |

  A class with one box scores ≈ 0 (missed) or ≈ 99.5 (found), and with 6 classes present that moves the mean by ~16.6 points.
  Segment 1 showed exactly this (DET07 / DET10 / DET11):
  - smoke, clipper (1 box): 0.0 / 0.0 / 99.5. That single box is the whole of DET11's smoke mAP50 jump (80.9 → 97.6);
  - clean, scissors (3 boxes): 59.7 / 83.0 / 61.0;
  - clean, irrigator (7 boxes): 47.4 / 80.7 / 78.5. These two classes produce the class-wise clean "gains" (+10.0 for DET10, +5.2 for DET11).

  By contrast, Ultralytics' own val mAP50 for the three detectors is 0.791 / 0.805 / 0.794.
- **Why class-agnostic AP50 fixes it.** It pools all boxes, so each GT box carries weight 1/795 (clean) or 1/217 (smoke), and one box moves it by well under a point. On the same three detectors it is stable:
  - smoke: 94.82 / 94.93 / 95.41;
  - clean: 96.49 / 96.97 / 96.41.

  It also matches how tracking is scored here: HOTA is class-agnostic, as in the paper (§2.2).
- **Risk the switch removes.** The screen bars are 0.5–1.0 points, but the class-wise subset metric moves 10–17 points on one box. A "no harm" screen (B1b–d) could therefore pass or fail on a single irrigator or scissors box. Its outcome decides which augmentations enter B1e, the ~10 h segment 3.
- **Trade-off, and why only the subsets switch.** Class-agnostic AP ignores class confusions (e.g. a hook labelled scissors), and those matter for HBGM, which gates association on class and keeps a per-class identity bank. Over all val, every class has ≥ 55 boxes (scissors 55, bipolar 268, clipper 294, irrigator 418, specimen bag 728, hook 2516, grasper 3299), so the overall class-wise mAP50 is stable and keeps that check. Only the subset criteria switch.
- **Segment 1 under the amended rule** (`decisions/B1{a,b}_amended_check.json`; the recorded decisions are not changed):
  - B1a: smoke AP50 +0.11, clean +0.48 → fail, as before.
  - B1b: mAP50 (all) +0.21, clean −0.08 → pass, as before.
- **Code.** `plan_phaseB.py` (`screen`, `screen-check`, B1e guard). The class-wise deltas are still written to the decision files, as report-only fields.
- **Dry run.** In a scratch copy: B1a/B1b reproduce; stand-ins for B1c/B1d pass through the new no-harm check; the B1e guard reads the agnostic clean AP50.

**Step 30, segment 2 result (2026-11-23 20:37 → 11-24 03:36, 418 min; 6.86 GPU-h of training): B3 rejected; B1c (blur) screen fail; B1d (fouled lens) screen pass. SB is still S0.**
Val only, no test. Dataset unchanged. A single copy ran (lock held). Decisions by `plan_phaseB.py`; B1c/B1d used the amended subset rule.

| Run | Val | Tracking at S0 params | Grid max |
|---|---|---|---|
| S0 (DET07, DIR02) | grasper mAP 86.9; det mAP50 80.46 | 67.01 | 67.01 |
| DIR10 GFz s0 (B3) | grasper mAP 84.6 | 64.05 | 65.30 |
| DIR11 GFz s1 | 83.4 | 64.78 | 66.08 |
| DIR12 GFz s2 | 83.9 | 64.85 | 65.02 |
| DET12 blur (B1c) | det mAP50 79.16 (−1.30) | 61.50 | — (screen) |
| DET13 fouling (B1d) | det mAP50 81.08 (+0.63) | 64.38 | — (screen) |

- **B3 is rejected.**
  - Seed mean at S0 params: mHOTA 64.56 (−2.45). At grid max: 65.46 (−1.55), intracorp HOTA −3.47.
  - Grasper operator mAP 84.0 (seed mean) is below DIR02's 86.9, so the second condition fails too.
  - GFz ran as designed (3 probing epochs, then 8 of 9 backbone blocks frozen, base LR never reduced) and converged to lower operator accuracy than the full fine-tuning. DIR02 stays.
- **B1c fails its screen, B1d passes.** B1e will use specular + fouling + YD5 balanced sampling.
- **Detector training is healthy.** DET12 val mAP50 0.783 and DET13 0.801 (DET07 0.791); settings identical to DET07.
- **The VID30 effect repeats.** At S0 params the two new detectors lose 5.5 and 2.6 mHOTA, all on VID30 (58.0 / 62.4 vs 66.6). VID110 is flat (67.1 / 67.7 vs 67.8). DetA 65.5 / 65.9 vs 66.5. Same pattern as segment 1.

**Correction to the screen-metric amendment (2026-11-24): the overall class-wise check is NOT stable at the 0.5 bar.**
- **What I claimed.** The amendment text said that the overall class-wise mAP50 is stable because every class has ≥ 55 boxes. Segment 2 shows that is wrong. Over the five detectors trained so far (DET07, DET10–13), on the same 7578 val boxes:
  - overall class-wise mAP50 ranges 79.16–81.56 (2.4 points), while class-agnostic AP50 ranges only 0.84 (91.99–92.82);
  - per-class AP ranges: scissors 10.4 (67.5–78.0, 55 boxes), irrigator 11.2, clipper 7.6, specimen bag 7.8.
- **The mechanism.** DET07's scissors AP (78.0) is the highest of the five, so every new detector is ~1 point behind on the overall mean. Scissors' 1/7 share contributes −0.74 to −1.49 to the overall deltas.
- **B1c's verdict is noise-driven.** Its overall delta is −1.30, of which scissors alone is −1.36; every other class sums to +0.06. Class-agnostic overall is +0.02. B1c would pass under a class-agnostic overall criterion.
- **What is kept.** The pre-registered rule and its verdict stand: changing the rule after seeing this result would be tuning on val. B1c (blur) stays out of B1e. The other three screens keep the same verdict under either metric (B1a fail; B1b and B1d pass).
- **What this means.** A ±0.5 bar on a single-seed detector is below the run-to-run scatter (2.4 points class-wise, 0.8 agnostic), so the B1a–d screens have little statistical power, and their passes say little too. B1e (3 seeds, tracking, grid max) is the only real Phase B detector decision.

### SurgiTrack step 31 — diagnostic: do the B1 detectors lose tracking because of a threshold mismatch? (pre-registered 2026-11-24, before any result; report only)

**User request (2026-11-24):** "run that check first", before the ~10 GPU-h segment 3. Val only, CPU only, no test. Nothing is decided by
this step, and no Phase B rule changes. Experiment: `experiments/track/TRK28_planB-det-grid_diag/` (`run_step31_diag.sh`, `scripts/diag_det_grid.py`).

**Question.** Every B1 detector tracked at S0's thresholds loses 2.6–5.5 val mHOTA against S0, all on VID30's intracorp identity, while
VID110 stays flat and DetA barely moves. Is that a confidence / threshold mismatch that re-tuning fixes, or a real association loss that
B1e (judged at its own 486-config grid maximum, intracorp guard −1.0) would inherit?

**Measured, for DET10 smoke (CACHE27), DET11 specular (CACHE28), DET12 blur (CACHE32) and DET13 fouling (CACHE33),** each with DIR02:
1. `plan_phaseB.py eval --grid` with S0's other params: the 486-config base grid and its maximum. Reported: mHOTA and HOTA per perspective, per-video mHOTA, intracorp and visibility IDs, and the winning config.
2. At each detector's grid-max config and at S0's config: `lost_sec` ∈ {5, 6, 7, 8} s (not in the grid; step 24 showed S0's curve is fragile at the 5 s cliff). Includes S0 (DET07) as a check: it must reproduce 64.44 / 66.99 / 67.01 / 66.20.

**Reading, fixed now:**
- **Threshold mismatch:** the detector's grid max is within −0.5 mHOTA of S0's (67.01) and its intracorp HOTA is within −1.0.
- **Real tracking loss:** still more than −1.0 mHOTA, or intracorp HOTA more than −1.0, at the grid max.
- **In between:** reported as such.

These are descriptive labels. B1e keeps its own pre-registered rule.

**Step 31 result (TRK28, 2026-11-24/25): all four B1 detectors get the pre-registered label "real tracking loss". Report only; nothing decided; no rule changed.**
- Val only, no test. Four 486-config grids (24 min in parallel) + lost_sec sweeps; 26 min in total. S0 check exact (64.44 / 66.99 / 67.01 / 66.20).
- S0: mHOTA 67.01, intracorp HOTA 67.1, AssA 67.7.

| Detector | Grid max mHOTA (Δ) | Intracorp HOTA Δ | VID110 / VID30 Δ | aHOTA (visual) Δ |
|---|---|---|---|---|
| DET10 smoke | 65.04 (−1.97) | −4.24 | −0.28 / −2.99 | +1.38 |
| DET11 specular | 64.31 (−2.70) | −5.57 | +0.19 / −4.45 | +0.44 |
| DET12 blur | 64.33 (−2.68) | −5.98 | −0.45 / −4.05 | +0.26 |
| DET13 fouling | 64.66 (−2.35) | −4.63 | −0.02 / −3.77 | +0.40 |

- Re-tuning recovers little; DetA is unchanged at grid max (65.4–66.4 vs 66.5). The loss is intracorp identity on VID30.
- aHOTA on the visual-degradation frames (B1e's target, 185 frames) is slightly higher for all four at grid max.
- **What it means for segment 3 (B1e).** Under B1e's pre-registered guards (mHOTA not lower; intracorp HOTA ≥ −1.0) every existing B1 detector would be rejected. Balanced sampling would have to undo a 4–6 point intracorp drop on VID30.
- **Caveats** (TRK28 `notes.md`):
  - There is no control detector (same recipe, another seed, no augmentation), so the cause is not established.
  - S0 was tuned on this val: DET07 is the val-best of four detectors, and the grid, `lost_sec` 7 s and NMS 0.3 were all chosen with its detections. S0's +2.5 from lost_sec 5 → 7 s is a VID30 cliff that the retrained detectors do not share, so some of the gap may be S0's selection advantage.
- **Open decision (user).** Options:
  1. A control run: DET07's recipe, seed 1, no augmentation (~3 GPU-h + 25 min CPU). If it also loses ≥ 2 mHOTA at grid max, the rule cannot accept any new detector on this val, and segment 3's outcome would say little.
  2. Run segment 3 as pre-registered.
  3. Skip segment 3 and close Phase B with SB = S0.

### Cloud retraining setup — 2026-12-02

User requested a shell script to set up and retrain on Vast.ai. `setup_vast.sh` installs an isolated Python 3.11.15
environment, the recorded CUDA 12.8 requirements, TrackEval and generic COCO/ImageNet weights. It then calls
`scripts/vast_retrain.py` for sequential DET07/DIR02 recipe reproductions, fresh validation caches and fixed-TRK22
tracking evaluation. Reserved IDs: DET17 / DIR13 / CACHE37 / TRK29; DET14–16 and CACHE34–36 remain reserved for Phase B.

The detector uses 640 px, batch 16, 60 epochs, patience 15 and seed 0. The estimator uses pad 0.5, letterbox,
within-class loss balance capped at 10, global attention, no geometry/SupCon/GFz, batch 32, LR 3e-4, 132 epochs,
patience 20 and seed 0. No automatic OOM batch reduction. TRK22 tracker parameters are copied from its selection
record without retuning; NMS IoU 0.3. Expected reference val mean HOTA 67.0103 is report-only for fresh training.

Paths for training, label remapping, YOLO/GT preparation and dataset snapshots now come from `scripts/paths.py`,
with environment overrides for DATA/WORK. The default WORK follows this checkout. Source data remains read-only.
The runner validates complete train/val frame uploads, requires the corrected VID30/VID31 mapping, checks
before/after size+mtime snapshots, and verifies its saved input/code/environment manifest on resume.
Existing runs cannot be overwritten; a resumed run skips complete stages and retains incomplete caches.

No cloud connection, dataset evaluation or training has been run during script development. All test-set data and
scores remain outside this workflow. If the historical evaluator is not supplied, official upstream TrackEval is
downloaded and its revision/source hashes recorded; this is not claimed to be the historical evaluator revision.

Local validation: Bash syntax and ShellCheck, Python compilation, all 15 HBGM synthetic regressions and 6 cloud
workflow tests pass. The new tests exercise relocated paths with spaces, corrected VID30 labels, no test GT generation,
source snapshot preservation, missing/partial datasets and checkpoint/overwrite guards. CUDA installation and training
remain unexecuted locally; validation HOTA for these new experiment IDs is not yet available.

### S3 dataset acquisition script — 2026-12-02

User supplied `s3://imran-cse499b/datasets/cholectrack20/` as loose S3 objects and requested a download shell script.
`download_dataset_s3.sh` uses read-only S3 operations (prefix listing and S3-to-local sync), defaults to the full
prefix, and optionally filters to Training/Validation. It installs AWS CLI when needed, supports existing AWS
credentials or interactive configuration, and keeps logs outside the dataset. It shares the cloud runner's lock
when used from this project. Repeated downloads may update local files to match S3, but never delete local-only
files or write to the bucket. This is data acquisition before the training read-only phase.

Post-download checks cover pending sync operations, corrected VID30 annotations via Training/VID31/VID31.json,
usable split/video counts and every annotated train/val frame path. No held-out scoring or test diagnostics are
performed. Bucket contents and access have not been checked against the live AWS service during development.

Validation: Bash syntax and ShellCheck pass, and 8 fake-AWS integration tests pass. They cover full-prefix vs
train/val filtering, paths with spaces, profiles/regions, credential and empty-prefix failures, failed/pending
transfers, missing corrected annotations, and the shared process lock. No real dataset download was performed.

### ZIP dataset download support — 2026-12-02

At the user's request, `download_dataset_s3.sh` now defaults to the newest ZIP in
`s3://imran-cse499b/datasets/cholectrack20-archives/`, matching the temporary ZIP uploader's destination.
`--source` can pin an exact ZIP URI; `--loose` preserves the old folder-sync workflow. ZIP mode checks size,
optional uploader SHA-256 metadata, archive CRCs, source identity before/after download and safe extraction paths.
It strips the `cholectrack20/` wrapper, supports train/val-only extraction, caches completed ZIPs, preserves identical
existing files and refuses different-file overwrites. Source dataset checks remain train/val-only. The S3 bucket
has not been accessed during development, so archive availability and live transfer remain unverified.

Validation: Bash syntax/ShellCheck and all 17 offline downloader tests pass. The ZIP tests use a synthetic archive
with the expected train/val frame counts and a fake AWS client, exercising full extraction, train/val-only extraction,
latest/archive selection, cached reruns with unchanged mtimes, checksum rejection, unsafe entries and overwrite guards.

### Download before creating the S3 archive — 2026-12-05

`temp_zip_upload_dataset.sh` now invokes the companion downloader in loose-object mode before creating and
uploading the ZIP. It forwards source, local destination, profile, region and optional credential configuration,
stops on a failed download/validation, and acquires the archive lock only after the downloader releases it.
The archive destination must be outside the source prefix, avoiding recursive archive downloads on future runs.

Validation: Bash syntax and ShellCheck pass. Four offline checks with a fake downloader and AWS client cover
download/archive/upload order, option forwarding, ZIP contents and checksum, unchanged source snapshots,
failed-download propagation, existing-output preservation and nested-prefix rejection. No live S3 transfer
or model training was performed.

### Optional detector batch 32 on Vast — 2026-12-05

The user reported completing cloud setup and downloading the dataset into
`/workspace/surgitrack_work/cholectrack20`, then launching the batch-16 command. They requested detector batch 32.
Added `--det-batch 16|32` to the shell/runner. Default detector batch remains 16; direction batch remains 32.
Batch 32 selects newly registered DET18 / DIR14 / CACHE38 / TRK30, starts from generic pretrained weights and
retains all existing run directories. This is a changed detector recipe, not a claim of equivalent results.
Batch settings are recorded in the manifest and summary. Same-run resume still requires matching code and settings.
The earlier command's remote progress is unknown; no cloud process was stopped or changed from this checkout.

Provided a four-file update archive for the configured cloud instance and instructions to stop the current run,
back up its source before updating, then launch batch 32. The source backup allows the old manifest to be restored
if the user later resumes the original batch-16 experiment. No automatic OOM batch reduction was added.

Validation: Bash syntax, ShellCheck, Python compilation, all 15 HBGM regressions and 8 cloud workflow tests pass.
New synthetic checks run both batch presets through the runner, verify actual training arguments, separate
outputs, preserved previous weights, recorded batch settings, overwrite rejection and resume-manifest enforcement.
No GPU training or validation scoring was performed locally; TRK30 HOTA is unmeasured.

### Final test workflow for cloud batch 32 — 2026-12-09

The user reported training complete and explicitly requested test evaluation. Remote training scores and
outputs have not been inspected from this checkout. Added `scripts/vast_test.py` for the completed
DET18/DIR14/CACHE38/TRK30 run, with reserved CACHE39 test detections and CACHE40 test direction features.
The runner uses frozen parameters from the training manifest, verifies checkpoint hashes against validation
inputs, requires the same environment and association/evaluation code, and gates test on reproduction of
the retrained run's validation HOTA. It does not require the historical TRK22 validation score of 67.01.

Test caches now honor `SURGITRACK_DATA` through paths.py instead of legacy workstation paths. Detection
caching refuses zero/partial frame decoding, and direction caching requires every detection's feature to
be populated. Test GT and the fixed OOB masks are regenerated; tracking uses the existing 25-fps protocol.
The new runner shares the setup/download lock and checks before/after source snapshots. It resumes cache
preparation with unchanged inputs and does not recompute a completed test score. Final outputs live under
TRK30/final_test; training records and the selected headline pipeline are preserved.

Instructions download only Testing MP4s/JSONs via loose S3 objects to avoid ZIP duplication and unneeded PNGs
on the user's 50-GB disk. The update package excludes experiment/research records so it cannot overwrite
the cloud training summary appended to those documents. No remote download, GPU inference or test scoring
has been executed during this local preparation.

Validation: Python 3.11.15 in an isolated WSL test environment, all 13 final-evaluation synthetic tests,
15 HBGM regressions and 8 cloud-training tests pass; Python compilation passes. Tests cover the completed-run
gate, altered weights/code/environment, dataset mutation, interrupted preparation/scoring, saved-score recovery
and prevention of repeat scoring. GPU cache generation and actual HOTA remain unverified locally.

### Fresh 832-px cloud training on a new GPU — 2026-12-11

The user clarified that this will run on a different GPU from a GitHub clone, then requested a fresh model
without a comparison to the batch-32 experiment. The active (832, 16) preset now trains both models fresh:
**DET20_vast-trk22_832_b16_fresh_s0**, **DIR15_vast-trk22_832_b16_fresh_s0**,
**CACHE42_val-vast-trk22_832_b16_fresh_s0**, **TRK32_vast-trk22_832_b16_fresh_s0**.
DET19 / CACHE41 / TRK31 remain reserved for an earlier DIR14-reuse proposal, superseded before launch.
No DIR14 restoration or previous experiment records are needed by the active preset.

DET20 initializes from generic YOLO11l weights: 832 px, detector batch 16, 60 epochs, patience 15, seed 0.
DIR15 initializes from ImageNet EfficientNet-B0 and retains the DIR02 recipe: batch 32, LR 3e-4, 132 epochs,
patience 20, pad 0.5, letterbox, within-class weighting capped at 10, global attention, seed 0. Training is
sequential. Validation detection uses 832 px, NMS IoU 0.3 and confidence 0.01. Tracker parameters are frozen
from TRK22's committed selection. OOM stops execution without changing the batch; snapshot and resume guards
remain active. The README documents cloning, setup, loose train/val data download and starting/resuming.

Validation completed 2026-12-12: Python 3.11.15 synthetic suites pass (13 cloud-training checks, 15 HBGM
regressions, 13 final-test workflow checks), Python compilation and Bash syntax/help/argument validation pass.
New checks cover fresh-instance training without previous artifacts, 832-px training/cache arguments,
detector batch 16, generic initialization, preservation of old outputs, stopping after detector failure,
resume-resolution validation and rejection of unregistered combinations. No GPU training has been launched;
TRK32 HOTA and actual GPU memory use remain unmeasured.

### Restore DIR14 and hold direction features fixed — 2026-12-12

After discussing the resolution/batch confound, the user requested downloading the previous direction
checkpoint from S3. Added `restore_vast_direction.py`: it searches the existing TRK30 backup prefix,
downloads only DIR14 best.pt/config.json/done.json from one backup, checks recipe and object metadata,
and records the source and file hashes. Incomplete downloads are staged and never installed as a model;
existing model files are never overwritten. No previous test score is accessed for this workflow.

Added explicit `--reuse-dir14` mode to setup and training. The previously published fresh presets remain
available. New IDs avoid reusing any registered outputs: DET21/CACHE43/TRK33 at 640 px and
DET22/CACHE44/TRK34 at 832 px, both detector batch 16, seed 0, generic YOLO11l initialization, 60 epochs,
patience 15, unchanged augmentation/optimizer settings. They share DIR14 and frozen TRK22 tracker
parameters. Each run pins direction file hashes in its manifest, checks them after detector training and
validation, and skips direction training entirely. For a controlled resolution comparison, run both on
the same GPU with unchanged inputs/code; comparing only against the previous batch-32 run remains confounded.

The local S3 listing attempt failed with InvalidAccessKeyId. No real checkpoint has been downloaded here;
the cloud command must use working AWS credentials on the target instance.

Validation: Python 3.11.15 synthetic tests pass (6 S3 restoration, 18 training, 15 HBGM, 13 final-test workflow),
as do Python compilation and Bash syntax/help/invalid-argument checks. Checks cover atomic restoration,
partial/mismatched backups, existing-file preservation, unchanged hashes on rerun, both resolutions sharing
DIR14 without direction training, missing or changed checkpoints, and resume guards. GPU training and HOTA
remain unmeasured; actual S3 transfer requires working credentials.

### Parallel environment setup and dataset download — 2026-12-12

The user requested running `setup_vast.sh --setup-only` alongside `download_dataset_s3.sh` in separate
terminals. These commands now share the project run lock, with separate exclusive locks preventing
duplicate environment setups or downloads. Training, final evaluation and DIR14 restoration retain
exclusive access to the run lock. The two scripts serialize their system-package installation steps
using an additional lock released before Python environment setup or S3 transfer. They now require
`flock` (util-linux) before bootstrap so locking applies before any package installation.

Added offline process tests with real OS file locks and simulated system installers/AWS. They cover
both launch orders, duplicate-job rejection, training exclusion, package-install serialization in both
orders, lock release after failure, and rejection of dataset destinations containing the checkout.
No experiment recipes or IDs changed; no source dataset, AWS account or GPU was accessed.

Validation: Python 3.11.15 passes all 7 locking tests (`python3.11 -B scripts/test_vast_locks.py`),
17 downloader tests, 18 training-workflow tests, 6 restoration tests and 13 final-evaluation workflow tests.
Python compilation and Bash syntax/help checks pass. The shell integration tests ran outside the local
macOS sandbox because its policy blocks `/dev/fd` logging redirection; all installers and AWS calls were
simulated. HBGM regressions could not start because this local Python environment lacks NumPy.
Actual Linux package installation, GPU setup and S3 transfer were not executed.

### TRK34 validation completed; final test requested — 2026-12-12

The user supplied the terminal completion log for DET22 (832 px, batch 16) + fixed DIR14, CACHE44/TRK34.
Reported validation HOTA: intraoperative 66.1, intracorporeal 57.8, visibility 62.0 (rounded terminal
values), mean **61.9644**. Snapshot comparison: 22,711 files before/after, no additions, removals or
size/mtime changes; DATASET UNCHANGED. The full remote records and detector AP have not been read locally.
No matched 640-px/batch-16 validation score was supplied, so no resolution-effect conclusion is drawn.

The user then explicitly requested the test command. Extended `vast_test.py` with experiment selection
(`--exp TRK34_vast-832_b16_dir14_s0`) and registered CACHE45/CACHE46. The test cache runs DET22 at its
832-px training size and uses DIR14; the runner checks the training manifest's direction file hashes and
reproduces the saved validation HOTA before scoring. Existing dataset, environment/code provenance,
interruption and no-repeat-scoring guards remain. The legacy batch-32 command retains TRK30/640-px behavior.
README instructions update only source files on the cloud so automatically appended experiment logs are
preserved, then download test MP4s/JSONs if needed. Held-out results must not guide resolution selection.

Validation: Python 3.11.15 passes all 20 final-test workflow checks, 15 HBGM regressions and 18 cloud-training
checks; compilation and CLI help pass. New checks cover explicit TRK34 selection, 832-px test caching,
distinct caches, wrong-resolution rejection, reused-direction config provenance, and ambiguous selectors.
No real test inference or scoring was performed during this code update.
