# Repository Guidelines

## Project Structure & Module Organization

This repository reproduces and extends SurgiTrack on CholecTrack20.

- `scripts/`: data preparation, detector/direction training, tracking, and evaluation. Centralize new paths and pipeline selections in `scripts/paths.py`.
- `data_prep/`: regenerable ground truth, YOLO datasets, and verification artifacts.
- `experiments/{det,dir,cache,track,analysis}/`: stage-specific configurations, logs, and results.
- `meta/`: historical reorganization script and manifest.
- `external/`: locally supplied third-party repositories and pretrained weights; excluded from Git.

Start with `EXPERIMENTS.md` for experiment lineage and `RESEARCH_LOG.md` for decisions.

## Build, Test, and Development Commands

Use Python 3.11 in a Linux/WSL environment compatible with the pinned CUDA 12.8 dependencies. Run commands from the repository root. Configure `DATA` and `WORK` in `scripts/paths.py`; check legacy absolute paths in verification scripts and dataset YAMLs. Supply external repositories, datasets, weights, and caches before pipeline execution.

- `python -m pip install -r requirements.txt`: install pipeline dependencies. `requirements-download.txt` belongs in a separate download environment.
- `python -m compileall -q scripts`: check Python syntax without running experiments.
- `python scripts/run_hbgm.py --split val --exp TRKnn_description --name baseline`: run validation tracking using configured caches.
- `python scripts/run_eval.py --split val --trackers TRKnn_description --tracker baseline`: evaluate those outputs with TrackEval.

Replace `TRKnn_description` with a new registered experiment name.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` functions/files, `PascalCase` classes, and uppercase constants. Follow nearby Python style; no formatter or linter is configured. Keep CLI parsing in `main()` with a main guard.

Name experiments `<STAGE><NN>_<description>`, such as `DET10_yolo11l_trial`. Never reuse IDs, including failed runs. Record inputs, settings, and outcomes in `EXPERIMENTS.md` and `RESEARCH_LOG.md`. Preserve explicit training settings; stop on OOM without automatically reducing batch size.

## Testing Guidelines & Dataset Safety

Run `python -B scripts/test_hbgm_fixes.py` for synthetic `unittest` regressions; no coverage threshold is enforced. `eval_*_test.py` evaluates held-out data. Validate changes on train/val and report tracking HOTA. Always pass `--split val` during development. Score test only at a development cycle's end when requested; never use test diagnostics for selection.

Keep source data read-only. Before/after long passes, record snapshots with `python scripts/dataset_snapshot.py <snapshot.tsv>` and compare using `python scripts/dataset_snapshot.py <before.tsv> <after.tsv>`; require `DATASET UNCHANGED`.

## Commit & Pull Request Guidelines

History contains only `Initial commit`, so no established message convention exists. Use concise imperative subjects. PRs should explain the change, reference issues/experiment IDs, and include reproduction commands and validation results. Commit code, configs, documentation, and small summaries; exclude licensed data, weights, caches, and bulk outputs per `.gitignore`.
