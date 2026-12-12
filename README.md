# SurgiTrack reproduction — workspace map

Reproducing and then improving **SurgiTrack** (Nwoye & Padoy, *MedIA* 2025) on **CholecTrack20**.
Paper: `../surgitrack_repo/surgi_track.pdf`. Dataset: `../data >/`, **read-only** (never written; see "Dataset safety").

| File | What it is |
|---|---|
| **`EXPERIMENTS.md`** | Registry: every experiment's ID, inputs, outputs, headline result and status. **Start here.** |
| **`RESEARCH_LOG.md`** | Narrative: findings, decisions, and the reasoning behind every experiment (§ numbers are cited everywhere). |
| `README.md` | This map. |

## Layout

```
work/
├── scripts/            all code; scripts/paths.py is the ONLY place that defines locations
├── external/           third-party code + pretrained weights (unmodified, except TrackEval's numpy-2 patch)
│   ├── TrackEval/  cholectrack20_repo/  ByteTrack/  BoT-SORT/
│   └── pretrained/     yolo11m.pt (COCO), yolo26n.pt (Ultralytics AMP check)
├── data_prep/          derived from the dataset, regenerable, no learned models
│   ├── gt_mot/         TrackEval ground truth, 3 perspectives × train/val/test (+ frame_map.txt per sequence)
│   ├── yolo_datasets/  YD1_misfiled-labels, YD2_remap, YD3_remap-neg  (YOLO format, images are symlinks)
│   ├── oob/            "Out of Body" screen segments per test video (+ template.png)
│   ├── gmc/            per-frame camera-motion warps for BoT-SORT (test)
│   └── verification/   dataset_verification.json, remap_check/ videos, snapshots/ (dataset integrity)
├── experiments/        one folder per experiment, ID-prefixed (see below)
│   ├── det/            DETnn  detector training runs (Ultralytics run folders + train.log + eval_test.log)
│   ├── dir/            DIRnn  direction-estimator training runs
│   ├── cache/          CACHEnn precomputed model outputs (detections, direction features)
│   ├── track/          TRKnn  tracking runs; each folder is a TrackEval "trackers root"
│   └── analysis/       ANAnn  analyses of other experiments
└── meta/               reorganisation script + manifest (old path → new path)
```

## Naming convention

`<STAGE><NN>_<short-description>` — e.g. `DET04_yolo11m-640_remap`, `TRK07_hbgm-grid-protocols-A-D`.

- **IDs are never reused or renumbered.** Failed or aborted runs keep their ID and say so (`DET02_..._aborted-oom`).
- **Lineage is in the name** when an experiment consumes others: `CACHE02_test-dirfeat_DET04-DIR01` = features from
  estimator DIR01 on detections of DET04. `ANA01_errors_TRK07-A` = analysis of config A from TRK07.
- `YDn` = YOLO datasets in `data_prep/yolo_datasets/`.
- The **current pipeline** (which detector / estimator / caches are "live") is set in `scripts/paths.py`, not in scripts.

Inside a tracking experiment: `TRKnn_x/CholecTrack20-<perspective>-<split>/<tracker>/data/VIDxx.txt` (MOT format, the
layout TrackEval expects) and `TRKnn_x/results/<split>/<tracker>.json|.pkl` (combined metrics / per-sequence HOTA).

## Adding an experiment

1. Take the next free ID for the stage (see `EXPERIMENTS.md`).
2. Run with that name, e.g. `train_det.py --name DET06_...`, `train_direction.py --name DIR02_...`,
   `run_hbgm.py --exp TRK08_... --name <tracker>`, `run_tracker.py <bytetrack|botsort> --exp TRKnn_...`,
   `run_eval.py --trackers TRKnn_... --tracker <name>`.
3. Add a row to `EXPERIMENTS.md` and an entry to `RESEARCH_LOG.md` §6.
4. If it becomes part of the pipeline, point the constant in `scripts/paths.py` at it.

## Where do I find …

| I want … | Look in |
|---|---|
| the headline result | `experiments/track/TRK22_lost-sec_valsel/` (`selection.json` with `pipeline_params` and `test`, `final_test/`, `notes.md`): 60.2 / 54.7 / 60.3. TRK16's pipeline + RI keyframes (TRK19) + step 21 tracker fixes (TRK20) + NMS 0.3 and `lost_sec` 7 s (TRK21/22). Previous: `TRK16_stitch-operator-grasper/` ← `TRK15_…` ← `TRK13_clean-reselection/` |
| the chosen detector weights | `experiments/det/DET07_yolo11l-640_remap/weights/best.pt` (selected on val tracking HOTA, TRK13) |
| the direction estimator | `experiments/dir/DIR02_fsl_pad050_letterbox_wcbal/best.pt` (+ `train.log`, `metrics.csv`, test results) |
| detections / features for tracking | `experiments/cache/CACHE12…`, `CACHE13…` (test, 25 fps), `CACHE09…` (val, 1 fps). Older experiments used CACHE01–06; pass `--test-dets/--test-dirfeat/--val-cache` to reproduce them |
| any tracker's scores | `experiments/track/TRKnn_*/results/` or re-score with `scripts/run_eval.py` |
| the A–D protocol table | `experiments/track/TRK07_hbgm-grid-protocols-A-D/results/protocols.json` |
| which label file belongs to which video | `scripts/labels.py` (VID30 frames ↔ VID31.json; VID31 excluded) |
| where an old path went | `meta/reorg_manifest_2026-10-25.json` |

## Test-set rule

No test leakage (user rule, `RESEARCH_LOG.md` §2.10): **the test set is for final testing only, never for gaining performance.**
- Everything is developed, selected and accepted on val (preferably val **tracking** HOTA) or train cross-validation.
- No test run after each step: test is scored once, at the end of a development cycle, when the user asks for it
  (`grid_stitch.py --score-test`).
- No test breakdowns or diagnostics of any kind, and test numbers are never cited as evidence for a design.

## Dataset safety

Every script opens the dataset read-only. Before and after any long pass, take a snapshot of all 22783 dataset files'
size + mtime and compare:
`python scripts/dataset_snapshot.py data_prep/verification/snapshots/<before>.tsv` …
`python scripts/dataset_snapshot.py <before>.tsv <after>.tsv` → must print `DATASET UNCHANGED`.

Environment: conda env `surgitrack` (`/home/imran/anaconda3/envs/surgitrack/bin/python`), RTX 4070 12 GB.
Pinned packages: `requirements.txt` (pipeline, Python 3.11, CUDA 12.8 torch); `requirements-download.txt` (Synapse download only).

## Vast.ai: retrain the TRK22 models

Download and extract the ZIP dataset with `download_dataset_s3.sh`. By default it selects the newest `.zip`
by S3 LastModified under `s3://imran-cse499b/datasets/cholectrack20-archives/`, the destination used by
`temp_zip_upload_dataset.sh`. The local destination defaults to `/workspace/cholectrack20`.
The script installs AWS CLI if missing and uses your cloud machine's AWS credentials:

```bash
# If credentials are not configured, enter them interactively on the cloud machine.
bash download_dataset_s3.sh --configure --dest /workspace/cholectrack20

# With existing credentials: download the newest ZIP and extract it.
bash download_dataset_s3.sh --dest /workspace/cholectrack20

# For a reproducible choice, pass the exact S3 ZIP URI printed by the uploader.
bash download_dataset_s3.sh --source s3://imran-cse499b/datasets/cholectrack20-archives/YOUR_ARCHIVE.zip

# Optional: extract only train/val (the whole ZIP is still downloaded).
bash download_dataset_s3.sh --train-val-only --dest /workspace/cholectrack20

# The original unarchived download remains available explicitly.
bash download_dataset_s3.sh --loose --dest /workspace/cholectrack20
```

Use `--profile NAME` / `--region REGION` if needed, and `--dry-run` to show the selected ZIP without downloading it.
`--setup-only` installs the CLI without downloading data. ZIP discovery needs `s3:ListBucket`; an explicit ZIP URI
needs `s3:GetObject` for the archive (and KMS decrypt permission when applicable). No archive is assumed to exist:
if the archive prefix is empty, upload a ZIP first or supply its actual URI.

To create the first archive from the loose S3 dataset, keep both shell scripts together and run:

```bash
bash temp_zip_upload_dataset.sh --data /workspace/cholectrack20
# Add --configure if AWS credentials have not been configured on this machine.
```

This downloads and validates the full dataset from `s3://imran-cse499b/datasets/cholectrack20/`,
then creates and verifies a ZIP outside the dataset directory and uploads it under a unique name to
`s3://imran-cse499b/datasets/cholectrack20-archives/`. A failed download stops the workflow before archiving
or uploading. It retains both the downloaded data and local ZIP. Allow space for both; `--profile` and
`--region` apply to download and upload, and `--source` overrides the loose dataset prefix.

ZIP mode checks the S3 size, CRCs and SHA-256 when the uploader's `sha256` metadata is available. Completed archives
are cached in `.vast/dataset-archives/` and reused after checking their identity and local SHA-256. An interrupted
object transfer restarts; it does not resume at a byte offset. ZIPs may contain a single `cholectrack20/` wrapper or
flat Training/Validation folders. Extraction places those folders directly under `--dest`, rejects unsafe paths,
symlinks and duplicate entries, preserves identical existing files, and refuses to overwrite different data.
Use a fresh destination when switching to an archive with changed files. Allow disk space for both compressed and
extracted data; the ZIP stays cached. `--train-val-only` reduces extracted size, not ZIP transfer size.

`--loose` retains the original [AWS CLI sync workflow](https://docs.aws.amazon.com/cli/latest/reference/s3/sync.html)
with default source `s3://imran-cse499b/datasets/cholectrack20/`. This mode can update existing local files to match S3.
Neither mode uploads, deletes remote objects, or deletes local-only files. Finish acquisition before training;
the downloader and training script share a process lock when run from the same project.

After acquisition, the script checks all annotated training and validation frame paths, split counts and the
corrected VID30 label file. Logs and installer files go in `.vast/`, outside the dataset. AWS keys are never embedded
in the script; `--configure` prompts in the cloud terminal outside the download log. The shell file remains standalone
and can run before the GPU/Python training setup.

Upload this project to an Ubuntu/Debian x86_64 NVIDIA GPU instance, and upload CholecTrack20's `Training/` and
`Validation/` folders to a separate dataset directory. Preserve `Training/VID31/VID31.json`: the label loader uses it
for VID30 validation frames and excludes VID31 from training. Historical trained weights, caches and test videos are
not required. The original training used an RTX 4070 with 12 GB VRAM; the script checks CUDA with a real GPU operation.
Provide enough disk for the dataset, Python/CUDA packages, generated datasets and checkpoints.

From the project root:

```bash
# Install Ubuntu packages, Python 3.11.15, requirements.txt, TrackEval and generic pretrained weights.
bash setup_vast.sh --setup-only

# tmux keeps training running after SSH disconnects (installed by setup).
tmux new -s surgitrack
bash setup_vast.sh --skip-setup --data /workspace/cholectrack20

# After an interrupted run, continue the same experiment without changing its recipe.
bash setup_vast.sh --skip-setup --resume --data /workspace/cholectrack20
```

Alternatively, `bash setup_vast.sh --data /workspace/cholectrack20` performs setup and training in one invocation.
The script needs root/passwordless sudo for apt during setup. It installs an isolated `.venv311`, leaves the host
driver alone, stops on dependency errors or OOM, and never silently changes pinned versions or batch sizes.
Dependency versions come from `requirements.txt`; TrackEval import dependencies are specified in the shell file.
The bootstrap uses [uv's managed Python installation](https://docs.astral.sh/uv/guides/install-python/).
The supported environment is a [Vast Linux Docker instance](https://docs.vast.ai/guides/instances/docker-environment).

`scripts/paths.py` accepts `SURGITRACK_DATA` and `SURGITRACK_WORK`; the shell sets both. Training/data preparation and
snapshots use that shared dataset path. The shell is part of this project and is not a standalone substitute for its
Python code and configuration files. Keep `experiments/track/TRK22_lost-sec_valsel/selection.json` when uploading.

The registered cloud runs are `DET17_vast-trk22_s0`, `DIR13_vast-trk22_s0`, `CACHE37_val-vast-trk22_s0` and
`TRK29_vast-trk22_s0`. New runs refuse existing output directories. Resume requires an unchanged run manifest,
environment, dataset snapshot and code; it skips completed stages and resumes saved checkpoints. An interruption
before the first checkpoint may require new experiment IDs, registered in both logs and configured in `paths.VAST_TRAIN_RUNS`.
Incomplete feature caches are retained under an `.incomplete-<time>` suffix and regenerated.

Training is sequential: YOLO11l at 640 px / batch 16 / up to 60 epochs / patience 15 / seed 0, then DIR02's
EfficientNet-B0 recipe at batch 32 / up to 132 epochs / patience 20 / seed 0 with within-class loss balancing.
Both initialize from generic pretrained weights. The runner builds fresh validation caches at NMS IoU 0.3, applies
the fixed TRK22 tracker parameters, and reports validation HOTA. It does not tune or score the test set.
Fresh training need not equal the historical 67.0103 validation HOTA.

To use detector batch **32**, pass `--det-batch 32`. Direction training already uses batch 32.
This selects separate IDs DET18 / DIR14 / CACHE38 / TRK30 in `paths.VAST_RUNS`; both models start from their
generic pretrained weights. The existing batch-16 outputs are retained. Changing files does not change an active
process, and the detector's checkpoint resume restores its saved settings, so stop the old training with Ctrl+C
and wait for the shell prompt before updating the source and launching this fresh experiment.

For an already configured cloud project, upload `surgitrack_batch32_update.tar.gz` into the project directory,
then run (using the user's dataset location):

```bash
cd /workspace/surgitrack_work
tar -czf .vast/source-before-batch32-$(date -u +%Y%m%dT%H%M%SZ).tar.gz setup_vast.sh scripts
tar -xzf surgitrack_batch32_update.tar.gz
bash setup_vast.sh --skip-setup --det-batch 32 --data /workspace/surgitrack_work/cholectrack20

# Resume this batch-32 experiment after a later interruption, with unchanged code/settings.
bash setup_vast.sh --skip-setup --det-batch 32 --resume --data /workspace/surgitrack_work/cholectrack20
```

### Fresh training on a new GPU: 832 px, detector batch 16

The preset `--det-imgsz 832 --det-batch 16` trains **DET20** (YOLO11l) and **DIR15** (EfficientNet-B0)
from generic pretrained weights. The detector uses 832 px, batch 16, up to 60 epochs, patience 15 and seed 0.
Direction training uses the existing DIR02 recipe at batch 32, up to 132 epochs, patience 20 and seed 0.
It builds **CACHE42** at 832-px detector inference and evaluates **TRK32** on validation using the frozen
TRK22 tracker parameters. Previous experiment checkpoints and records are not required.

On the new GPU instance, clone the repository revision containing this preset, install the environment,
and download the train/validation dataset as loose files to avoid retaining a ZIP alongside the dataset:

```bash
cd /workspace
git clone https://github.com/Nik9ight/MITT.git surgitrack_work
cd surgitrack_work
bash setup_vast.sh --setup-only
bash download_dataset_s3.sh --configure --loose --train-val-only \
  --dest "$PWD/cholectrack20"

# Keep the long training run alive across SSH disconnects.
tmux new -s surgitrack832
bash setup_vast.sh --skip-setup --det-imgsz 832 --det-batch 16 \
  --data /workspace/surgitrack_work/cholectrack20
```

Use `--configure` to enter AWS credentials on the new instance; omit it if AWS access is already configured.
You can run `bash setup_vast.sh --setup-only` and the dataset download in separate terminals at the same
time, from the same checkout. Both require `flock` (install `util-linux` if missing). Their system-package
installation steps wait for each other; environment installation and dataset transfer can then overlap.
Both commands must finish before starting training. For an interruption after a checkpoint has been
saved, resume the same experiment with unchanged code/settings:

```bash
bash setup_vast.sh --skip-setup --det-imgsz 832 --det-batch 16 --resume \
  --data /workspace/surgitrack_work/cholectrack20
```

OOM stops the run without reducing batch size. Dataset snapshots guard the source data; validation HOTA
is recorded after training. This command performs no test-set scoring.
Results: `experiments/track/TRK32_vast-trk22_832_b16_fresh_s0/summary.json`.
Weights: `experiments/det/DET20_vast-trk22_832_b16_fresh_s0/weights/best.pt` and
`experiments/dir/DIR15_vast-trk22_832_b16_fresh_s0/best.pt`.

### Reuse DIR14 from S3 for a detector-resolution experiment

After cloning the updated code, configuring the environment and downloading train/validation data as above,
restore the completed direction estimator on the new GPU. If the repository is already cloned, update it
with `git pull --ff-only` before starting a run. The downloader uses the cloud instance's AWS credentials:

```bash
# Install AWS CLI and configure credentials if needed. Omit --configure when access already works.
bash download_dataset_s3.sh --setup-only --configure
python3 scripts/restore_vast_direction.py
```

The default search prefix is `s3://imran-cse499b/results/TRK30_vast-trk22_b32_s0/`. It finds the most recently
uploaded DIR14 `best.pt`, then downloads that copy's `config.json` and `done.json`. Pass `--source` with a
specific S3 backup prefix to choose one explicitly; `--profile` and `--region` are also supported.
An incomplete newest backup is an error, not a reason to silently use an older checkpoint.
Only those three files are downloaded into `experiments/dir/DIR14_vast-trk22_b32_s0/`.
The helper records source URIs, ETags, sizes and SHA-256 hashes in `restore.json`, validates the recipe,
and installs the folder after all downloads succeed. Existing files are checked and never replaced.
It shares the setup/training lock. It does not download detector weights, caches, logs or test scores.

Run the requested 832-px detector while keeping DIR14 fixed:

```bash
bash setup_vast.sh --skip-setup --reuse-dir14 --det-imgsz 832 --det-batch 16 \
  --data /workspace/surgitrack_work/cholectrack20
```

This selects **DET22 / DIR14 / CACHE44 / TRK34**, trains only the detector, and reports validation HOTA.
To isolate resolution, also run the matched **640-px, batch-16** baseline on the same GPU:

```bash
bash setup_vast.sh --skip-setup --reuse-dir14 --det-imgsz 640 --det-batch 16 \
  --data /workspace/surgitrack_work/cholectrack20
```

That selects **DET21 / DIR14 / CACHE43 / TRK33**. Run the two sequentially in either order, keeping the code,
dataset, generic weights and DIR14 files fixed. Compare detector validation mAP/recall and tracking HOTA;
the earlier 640-px **batch-32** experiment alone does not isolate input resolution. A single seed is not a
measurement of run-to-run variability. No test evaluation is performed by these commands.
For resume, repeat the original command with `--resume`, including `--reuse-dir14` and the same size/batch.

### Final test of the completed 832-px run (TRK34)

The user requested this after reporting completed TRK34 validation (mean HOTA 61.9644, dataset unchanged).
The test runner now accepts `--exp TRK34_vast-832_b16_dir14_s0`: it uses DET22 at **832 px**, fixed DIR14,
and the saved tracker parameters. CACHE45/CACHE46 are separate test caches; results are written to
`experiments/track/TRK34_vast-832_b16_dir14_s0/final_test/summary.json`.

On an existing cloud run, update just the test code and registry so the cloud's appended experiment
records remain intact. Keep the source backup if you later need to resume a manifest-locked training run:

```bash
cd /workspace/surgitrack_work
mkdir -p .vast
tar -czf ".vast/source-before-trk34-test-$(date -u +%Y%m%dT%H%M%SZ).tar.gz" scripts
git fetch origin
git restore --source=origin/main -- scripts/paths.py scripts/vast_test.py scripts/test_vast_test.py

# If Testing MP4s/JSONs have not been downloaded, fetch only those files (no ZIP or PNG frames).
AWS=.vast/bin/aws
[ -x "$AWS" ] || AWS=aws
flock -n .vast/run.lock "$AWS" s3 sync \
  s3://imran-cse499b/datasets/cholectrack20/Testing/ \
  "$PWD/cholectrack20/Testing/" \
  --exclude '*' --include '*.mp4' --include '*.json' --no-progress
```

After the download succeeds, run in a persistent terminal:

```bash
export SURGITRACK_DATA="$PWD/cholectrack20"
export SURGITRACK_WORK="$PWD"
set -o pipefail
.venv311/bin/python -u -B scripts/vast_test.py --exp TRK34_vast-832_b16_dir14_s0 \
  2>&1 | tee ".vast/test-trk34-$(date -u +%Y%m%dT%H%M%SZ).log"
```

The runner first reproduces the completed validation score, checks the reused direction hashes, training
resolution, weights, environment and inference/tracking code, then scores the test set with frozen settings.
Dataset snapshots, interrupted-cache recovery and the completed-score guard also apply. Do not use this
test result for choosing detector resolution or other settings. `--det-batch 32` still selects the older
TRK30 run; use the explicit TRK34 name for the 832-px model.

### Final test of the completed batch-32 cloud run

Use this only at the end of development when final test evaluation is requested. The user requested it on
2026-12-09. `scripts/vast_test.py` evaluates DET18 + DIR14 with the TRK22 parameters saved in TRK30's training
manifest. It requires TRK30's completed `summary.json`, both checkpoints and CACHE38; finishing detector
training alone is not enough. The validation gate reproduces **this retrained run's** recorded HOTA, not the
historical 67.01. It refuses mismatched weights, changed association/evaluation code or a changed environment.

Install the cloud test update before running: `scripts/vast_test.py`, `scripts/test_vast_test.py`, `scripts/paths.py`,
`scripts/cache_dets.py` and `scripts/cache_dirfeat.py`. Back up the cloud `scripts/` directory first. The two cache
helpers now read `paths.DATA / "Testing"` and reject incomplete decoding/feature output. Training manifests and
results remain unchanged; restoring the pre-update source tree is necessary if the old training workflow must
later be resumed, because its resume guard hashes every script.

Only the test MP4s and annotation JSONs are needed; avoid the ZIP and test PNG frames on a small disk:

```bash
cd /workspace/surgitrack_work
AWS=.vast/bin/aws
[ -x "$AWS" ] || AWS=aws
flock -n .vast/run.lock "$AWS" s3 sync \
  s3://imran-cse499b/datasets/cholectrack20/Testing/ \
  "$PWD/cholectrack20/Testing/" \
  --exclude '*' --include '*.mp4' --include '*.json' --no-progress

export SURGITRACK_DATA="$PWD/cholectrack20"
export SURGITRACK_WORK="$PWD"
.venv311/bin/python -B scripts/vast_test.py --det-batch 32
```

Finish the download successfully before starting evaluation. It needs room for the test videos plus new
detection and feature caches. Use a persistent terminal (e.g. tmux) for the long run. The evaluator holds the
same project lock as setup/download, snapshots the source dataset before/after and requires `DATASET UNCHANGED`.
It builds test GT, fixed-template OOB masks, CACHE39 detections (640 px, confidence 0.01, NMS 0.3) and CACHE40
DIR14 features, then tracks at 25 fps with the frozen TRK22 settings. GPU feature extraction uses one worker;
CPU tracking uses two workers by default (`--procs` can change CPU concurrency).

Results: `experiments/track/TRK30_vast-trk22_b32_s0/final_test/summary.json`, with combined HOTA/IDF1 per
perspective and mean HOTA. No additional `run_eval.py` command is necessary. Repeating the command resumes
cache preparation or displays the saved completed result; a test evaluation interrupted without a saved
score requires log inspection instead of silently scoring again. Test diagnostics must not guide tuning.
The historical `score_final_test.py` remains specific to DET07/DIR02 and is not the cloud-run command.

Synthetic verification: `python -B scripts/test_vast_test.py` (no GPU, real data or held-out evaluation).

The update contains only `setup_vast.sh`, `scripts/paths.py`, `scripts/vast_retrain.py` and
`scripts/test_vast_retrain.py`. The source backup matters: resuming the pre-update batch-16 run requires
restoring its original source files to satisfy the manifest check. Batch 32 increases GPU memory use and changes
the historical detector recipe; validation HOTA must be measured. OOM still stops without reducing the batch.
Batch-32 results go to `experiments/track/TRK30_vast-trk22_b32_s0/summary.json`.

Outputs to save before deleting the instance:

- `experiments/det/DET17_vast-trk22_s0/` and `experiments/dir/DIR13_vast-trk22_s0/`: weights, configs and training logs.
- `experiments/cache/CACHE37_val-vast-trk22_s0/`: validation detections/features plus input weight hashes.
- `experiments/track/TRK29_vast-trk22_s0/`: manifest, dataset snapshots, metrics and `summary.json`.
- `.vast/`: setup/run logs, environment package list, TrackEval revision and bootstrap assets.

If the original patched `external/TrackEval/` is supplied, setup preserves it except for the NumPy alias compatibility
patch. Otherwise it clones official upstream and records the commit and source hashes; this does not establish that
the evaluator revision matches the historical run. Source data is read-only, with `DATASET UNCHANGED` required after
the run. Setup/training must be validated on the actual cloud instance; no local CUDA training is implied.
