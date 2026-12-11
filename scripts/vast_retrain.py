"""Cloud detector training at 640/832 px with fresh or reused direction weights. Validation only."""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import paths
from labels import load_labels, videos
from restore_vast_direction import direction_inputs


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preflight():
    if paths.WORK.is_relative_to(paths.DATA):
        raise ValueError("The project/output directory must be outside the source dataset.")
    # Exact train/val frame counts protect against missing uploads and the VID30/VID31 label mix-up.
    for split, expected_videos, expected_frames in (("Training", 9, 14231), ("Validation", 2, 4430)):
        dirs = videos(paths.DATA / split)
        if len(dirs) != expected_videos:
            raise ValueError(f"{split}: expected {expected_videos} usable videos, found {len(dirs)}")
        n = 0
        for vd in dirs:
            annotations = load_labels(vd)["annotations"]
            n += len(annotations)
            for key in annotations:
                frame = vd / "Frames" / f"{int(key):06d}.png"
                if not frame.is_file():
                    raise FileNotFoundError(f"Missing source frame: {frame}")
        if n != expected_frames:
            raise ValueError(f"{split}: expected {expected_frames} annotated frames, found {n}")
        print(f"Dataset OK: {split}, {len(dirs)} videos, {n} annotated frames", flush=True)


def command(script, *args):
    argv = [sys.executable, "-B", str(paths.SCRIPTS / script), *map(str, args)]
    print("RUN", " ".join(argv), flush=True)
    subprocess.run(argv, cwd=paths.WORK, check=True)


def train(stage, folder, checkpoint, best, args, resume):
    if (folder / "done.json").exists():
        if not best.is_file():
            raise FileNotFoundError(f"Completed {stage} has no best weights: {best}")
        print(f"{stage}: already complete", flush=True)
        return
    extra = []
    if folder.exists():
        if not resume or not checkpoint.is_file():
            raise RuntimeError(f"{folder} already exists without a resumable checkpoint. Preserve it and use new IDs.")
        extra = ["--resume"]
    command("train_det.py" if stage == "detector" else "train_direction.py", *args, *extra)
    if not best.is_file() or not (folder / "done.json").is_file():
        raise RuntimeError(f"{stage} did not produce its completion marker and best weights")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--det-batch", type=int, choices=sorted(paths.VAST_RUNS), default=16,
                    help="detector batch; 32 selects separate experiment IDs and starts from pretrained weights")
    ap.add_argument("--det-imgsz", type=int, choices=sorted({size for size, _ in paths.VAST_TRAIN_RUNS}), default=640,
                    help="detector size; 832 requires batch 16")
    ap.add_argument("--reuse-dir14", action="store_true", help="reuse completed DIR14; train only a batch-16 detector")
    a = ap.parse_args()
    key = (a.det_imgsz, a.det_batch)
    runs = paths.VAST_REUSE_RUNS if a.reuse_dir14 else paths.VAST_TRAIN_RUNS
    if key not in runs:
        ap.error(f"Unregistered detector size/batch {key}; 832 px and DIR14 reuse require batch 16")
    preflight()
    names = runs[key]
    reused = direction_inputs() if a.reuse_dir14 else None
    training = dict(detector_imgsz=a.det_imgsz, detector_batch=a.det_batch, direction_batch=32)
    print(f"Detector size: {a.det_imgsz}; batch: {a.det_batch}; tracking output: {names['track']}", flush=True)
    root = paths.track_exp(names["track"])
    det, direction = paths.DET / names["det"], paths.DIR / names["direction"]
    cache = paths.CACHE / names["cache"]
    # Keep this reproduction tied to TRK22 even if the live pipeline changes later.
    selection_path = paths.TRACK / "TRK22_lost-sec_valsel" / "selection.json"
    selection = json.loads(selection_path.read_text())
    model = paths.PRETRAINED / "yolo11l.pt"
    if not model.is_file():
        raise FileNotFoundError(f"Missing generic pretrained weights: {model}. Run setup first.")
    sources = [*sorted(paths.SCRIPTS.glob("*.py")), paths.WORK / "setup_vast.sh",
               paths.WORK / "requirements.txt", selection_path]
    manifest = dict(names=names, data=str(paths.DATA), seed=0, training=training,
                    pipeline_params=selection["pipeline_params"],
                    source_sha256={str(p.relative_to(paths.WORK)): digest(p) for p in sources},
                    pretrained_sha256=digest(model),
                    environment_sha256=digest(paths.VAST_SETUP / "environment.txt"),
                    trackeval_sha256={str(p.relative_to(paths.TRACKEVAL)): digest(p)
                                      for p in sorted((paths.TRACKEVAL / "trackeval").rglob("*.py"))})
    if reused:
        manifest["direction_source"] = reused
        print(f"Reusing {names['direction']}; direction training will be skipped", flush=True)
    record = root / "manifest.json"
    if a.resume:
        if not record.is_file() or json.loads(record.read_text()) != manifest:
            raise RuntimeError("Resume needs the same dataset path, source, environment, weights and run manifest.")
    else:
        for folder in [root, det, cache] + ([] if reused else [direction]):
            if folder.exists():
                raise FileExistsError(f"Refusing to reuse {folder}. Use --resume with the same size/batch/direction mode or register new experiment IDs in paths.py.")
        root.mkdir(parents=True)
        record.write_text(json.dumps(manifest, indent=2) + "\n")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    before, after = root / f"before-{stamp}.tsv", root / f"after-{stamp}.tsv"
    command("dataset_snapshot.py", before)
    baseline = root / "dataset_snapshot.tsv"
    if baseline.is_file():
        if baseline.read_bytes() != before.read_bytes():
            raise RuntimeError("Dataset changed since this run began; refusing to resume with different inputs.")
    else:
        baseline.write_bytes(before.read_bytes())
    summary = None
    try:
        if (root / "summary.json").is_file():
            print("This run is already complete:", root / "summary.json")
            return
        # A fresh derived folder avoids copying absolute symlinks from the old workstation.
        dataset = root / "yolo"
        if not (root / "dataset_ready.json").exists():
            command("build_yolo.py", "--out", dataset)
            command("convert_gt.py", "--splits", "val")
            (root / "dataset_ready.json").write_text(json.dumps(dict(data=str(paths.DATA))))
        train("detector", det, det / "weights" / "last.pt", det / "weights" / "best.pt", [
            "--model", model, "--data", dataset / "cholectrack20.yaml", "--name", names["det"],
            "--imgsz", a.det_imgsz, "--batch", a.det_batch, "--epochs", "60", "--patience", "15", "--seed", "0"], a.resume)
        if reused:
            if direction_inputs() != reused:
                raise RuntimeError("DIR14 changed during detector training")
        else:
            train("direction", direction, direction / "ckpt.pt", direction / "best.pt", [
                "--name", names["direction"], "--pad", "0.5", "--resize", "letterbox", "--batch", "32",
                "--epochs", "132", "--patience", "20", "--lr", "0.0003", "--workers", "8",
                "--balance", "within_class", "--weight-cap", "10", "--attn", "global", "--seed", "0"], a.resume)
        cache_inputs = dict(detector_sha256=digest(det / "weights" / "best.pt"),
                            direction_sha256=digest(direction / "best.pt"), imgsz=a.det_imgsz, nms_iou=0.3)
        cache_record = cache / "inputs.json"
        complete = cache_record.is_file() and all((cache / f"{v}.npz").is_file() for v in ("VID110", "VID30"))
        if complete:
            if json.loads(cache_record.read_text()) != cache_inputs:
                raise RuntimeError("Existing cache was produced by different weights/settings.")
        else:
            if cache.exists():
                # Retain incomplete outputs for diagnosis; cache_val refuses to overwrite arrays.
                preserved = cache.with_name(cache.name + ".incomplete-" + stamp)
                cache.rename(preserved)
                print("Preserved incomplete cache:", preserved, flush=True)
            command("cache_val.py", "--det", names["det"], "--est", names["direction"],
                    "--out", names["cache"], "--imgsz", a.det_imgsz, "--iou", "0.3")
            cache_record.write_text(json.dumps(cache_inputs, indent=2) + "\n")
        from run_hbgm import default_caches, run_config
        caches = {**default_caches(), "val": names["cache"]}
        score, _ = run_config("val", "TRK22_fixed", selection["pipeline_params"], root=root, procs=2, caches=caches)
        if reused and direction_inputs() != reused:
            raise RuntimeError("DIR14 changed during validation")
        summary = dict(names=names, training=training, split="val", mean_HOTA=score["mean_HOTA"],
                       original_TRK22_val=selection["winner_val"],
                       note=f"Fresh YOLO11l at {a.det_imgsz} px/batch {a.det_batch}; "
                            f"direction {'reused DIR14' if reused else 'fresh DIR02 recipe'}; "
                            "fixed TRK22; numerical equality is not assumed.")
        if reused:
            summary["direction_source"] = reused
    finally:
        command("dataset_snapshot.py", after)
        command("dataset_snapshot.py", before, after)
        if before.read_bytes() != after.read_bytes():
            raise RuntimeError("DATASET CHANGED: inspect the snapshot comparison before continuing.")
    if summary is not None:
        (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        message = (f"\nCloud reproduction completed ({stamp}): {names['det']} + {names['direction']}, "
                   f"detector {a.det_imgsz} px/batch {a.det_batch}, "
                   f"direction {'reused DIR14' if reused else 'trained at batch 32'}, "
                   f"fixed TRK22 settings; validation mean HOTA {summary['mean_HOTA']:.4f}. "
                   f"Manifest/results: experiments/track/{names['track']}/. No test evaluation.\n")
        for doc in ("EXPERIMENTS.md", "RESEARCH_LOG.md"):
            with (paths.WORK / doc).open("a") as f:
                f.write(message)
        print(message, flush=True)


if __name__ == "__main__":
    main()
