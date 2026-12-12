"""Final 25-fps test evaluation of a registered cloud run, using its frozen TRK22 settings.

Run only when final test evaluation is requested. Set SURGITRACK_DATA to the downloaded dataset.
Re-running resumes preparation or displays the saved test result; completed test scores are never recomputed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import paths

TEST_VIDS = ("VID01", "VID06", "VID07", "VID111", "VID12", "VID25", "VID39", "VID92")
PERSP = ("intraoperative", "intracorporeal", "visibility")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def command(script, *args):
    argv = [sys.executable, "-B", str(paths.SCRIPTS / script), *map(str, args)]
    print("RUN", " ".join(argv), flush=True)
    subprocess.run(argv, cwd=paths.WORK, check=True)


def training_inputs(run):
    # Integer batch selection is retained for the original `--det-batch 32` command.
    exp = paths.VAST_RUNS[run]["track"] if isinstance(run, int) else run
    recipe = paths.VAST_FINAL_TEST_RUNS[exp]
    names = recipe["names"]
    batch, imgsz = recipe["detector_batch"], recipe["detector_imgsz"]
    parent = paths.TRACK / names["track"]
    summary, manifest = read(parent / "summary.json"), read(parent / "manifest.json")
    if summary["split"] != "val" or summary["names"] != names or manifest["names"] != names:
        raise RuntimeError("Training summary/manifest does not match the selected cloud run")
    for record in (summary, manifest):
        training = record.get("training", {})
        # Older 640-px manifests predate the explicit resolution field.
        if training.get("detector_batch") != batch or training.get("detector_imgsz", 640) != imgsz:
            raise RuntimeError("Detector batch/resolution differs from the registered training run")
    if manifest["data"] != str(paths.DATA):
        raise RuntimeError("Use the same dataset path as training")
    selection = read(paths.TRACK / "TRK22_lost-sec_valsel/selection.json")
    params = manifest["pipeline_params"]
    if params != selection["pipeline_params"]:
        raise RuntimeError("Frozen training parameters differ from TRK22")
    # The cache portability patches are allowed; inference/association/evaluation code must be unchanged.
    for name in ("direction_model.py", "train_direction.py", "crops.py", "hbgm.py", "stitch.py",
                 "run_hbgm.py", "run_eval.py", "dets.py", "labels.py", "convert_gt.py", "find_oob.py"):
        if digest(paths.SCRIPTS / name) != manifest["source_sha256"][f"scripts/{name}"]:
            raise RuntimeError(f"Training/evaluation code changed since validation: {name}")
    det = paths.DET / names["det"] / "weights/best.pt"
    direction = paths.DIR / names["direction"] / "best.pt"
    for folder in (det.parent.parent, direction.parent):
        read(folder / "done.json")
    if recipe.get("reuse_direction"):
        source = manifest.get("direction_source", {})
        hashes = {name: digest(direction.parent / name) for name in ("best.pt", "config.json", "done.json")}
        if source.get("direction") != names["direction"] or source.get("sha256") != hashes:
            raise RuntimeError("Reused direction artifacts differ from the training manifest")
    val = paths.CACHE / names["cache"]
    recorded = read(val / "inputs.json")
    expected = dict(detector_sha256=digest(det), direction_sha256=digest(direction), imgsz=imgsz, nms_iou=0.3)
    if recorded != expected:
        raise RuntimeError("Weights do not match those used for completed validation")
    environment = subprocess.check_output([sys.executable, "-m", "pip", "freeze"])
    if hashlib.sha256(environment).hexdigest() != manifest["environment_sha256"]:
        raise RuntimeError("Python environment differs from the completed training environment")
    caches = {**recipe["caches"], "val": names["cache"]}
    inputs = dict(names=names, data=str(paths.DATA), weights=expected, params=params, caches=caches,
                  training_manifest_sha256=digest(parent / "manifest.json"),
                  training_summary_sha256=digest(parent / "summary.json"),
                  direction_config_sha256=digest(direction.parent / "config.json"),
                  val_cache_sha256={v: digest(val / f"{v}.npz") for v in ("VID110", "VID30")},
                  source_sha256={p.name: digest(p) for p in sorted(paths.SCRIPTS.glob("*.py"))},
                  environment_sha256=hashlib.sha256(environment).hexdigest(),
                  trackeval_sha256={str(p.relative_to(paths.TRACKEVAL)): digest(p)
                                   for p in sorted((paths.TRACKEVAL / "trackeval").rglob("*.py"))})
    if inputs["trackeval_sha256"] != manifest["trackeval_sha256"]:
        raise RuntimeError("TrackEval differs from the completed training environment")
    return parent, det, summary, inputs


def preflight_videos():
    import cv2
    root = paths.DATA / "Testing"
    actual = {p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("VID")}
    if actual != set(TEST_VIDS):
        raise RuntimeError(f"Testing must contain exactly the 8 test video folders; found {sorted(actual)}")
    counts = {}
    for vid in TEST_VIDS:
        label = read(root / vid / f"{vid}.json")
        cap = cv2.VideoCapture(str(root / vid / f"{vid}.mp4"))
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or n <= 0 or (vid == "VID39" and n <= 70000):
                raise RuntimeError(f"Missing or unreadable test video: {vid}")
            if abs(cap.get(cv2.CAP_PROP_FPS) - 25) > 0.01 or not label["annotations"]:
                raise RuntimeError(f"{vid}: expected 25-fps video and nonempty annotations")
            if max(map(int, label["annotations"])) >= n:
                raise RuntimeError(f"{vid}: video does not cover the annotated frames")
            counts[vid] = n
        finally:
            cap.release()
    return counts


def preserve_incomplete(folder):
    """Cache helpers skip NPZs; preserve an interrupted NPZ without metadata so it is rebuilt."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    for vid in TEST_VIDS:
        array = folder / f"{vid}.npz"
        if array.exists() and not (folder / f"{vid}.json").is_file():
            array.rename(folder / f"{vid}.incomplete-{stamp}.npz")


def show(result):
    for p in PERSP:
        print(f"{p:15s} HOTA {result[p]['HOTA']:.2f}  IDF1 {result[p]['IDF1']:.2f}")
    print(f"Mean test HOTA: {result['mean_HOTA']:.4f} (25 fps)")


def evaluate(run, procs):
    parent, det, val, inputs = training_inputs(run)
    imgsz = inputs["weights"]["imgsz"]
    root = parent / "final_test"
    record = root / "manifest.json"
    if record.is_file():
        if read(record) != inputs:
            raise RuntimeError("Final-test inputs changed; refusing to reuse caches or scores")
    else:
        if root.exists() or any((paths.CACHE / inputs["caches"][k]).exists()
                                for k in ("test_dets", "test_dirfeat")):
            raise FileExistsError("Unregistered final-test outputs exist; preserve them and investigate")
        root.mkdir(parents=True)
        save(record, inputs)
    counts = preflight_videos()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    before, after = root / f"before-{stamp}.tsv", root / f"after-{stamp}.tsv"
    command("dataset_snapshot.py", before)
    baseline = root / "dataset_snapshot.tsv"
    if baseline.exists() and baseline.read_bytes() != before.read_bytes():
        raise RuntimeError("Dataset changed since final-test preparation began")
    if not baseline.exists():
        baseline.write_bytes(before.read_bytes())
    result = None
    try:
        if (root / "summary.json").exists():
            result = read(root / "summary.json")
        else:
            from run_hbgm import run_config
            params, caches = inputs["params"], inputs["caches"]
            gate, _ = run_config("val", "final_val_gate", params, root=root, procs=procs,
                                 quiet=True, caches=caches)
            if abs(gate["mean_HOTA"] - val["mean_HOTA"]) > 1e-9:
                raise RuntimeError(f"Val gate failed: {gate['mean_HOTA']} vs trained run {val['mean_HOTA']}")
            print(f"Validation reproduced: {gate['mean_HOTA']:.4f}", flush=True)
            result_path = root / "results/test/TRK22_fixed.json"
            if result_path.exists():
                # Recover an evaluation interrupted after scoring; do not score it again.
                result = read(result_path)
            elif (root / "test_started.json").exists():
                raise RuntimeError("Test evaluation was interrupted without a saved score; inspect logs before retrying")
            else:
                command("convert_gt.py", "--splits", "test")
                paths.OOB.mkdir(parents=True, exist_ok=True)
                if not (root / "oob_done.json").exists():
                    command("find_oob.py")
                    for vid, count in counts.items():
                        if read(paths.OOB / f"{vid}.json")["n_frames"] != count:
                            raise RuntimeError(f"Incomplete OOB scan: {vid}")
                    save(root / "oob_done.json", {v: digest(paths.OOB / f"{v}.json") for v in TEST_VIDS})
                if read(root / "oob_done.json") != {v: digest(paths.OOB / f"{v}.json") for v in TEST_VIDS}:
                    raise RuntimeError("OOB masks changed since cache preparation")
                for key in ("test_dets", "test_dirfeat"):
                    preserve_incomplete(paths.CACHE / caches[key])
                command("cache_dets.py", det, imgsz, "--conf", 0.01, "--iou", 0.3, "--out", caches["test_dets"])
                for vid, count in counts.items():
                    meta = read(paths.CACHE / caches["test_dets"] / f"{vid}.json")
                    if (meta["frames_decoded"] != count or meta["iou"] != 0.3 or meta["conf"] != 0.01
                            or meta["imgsz"] != imgsz or Path(meta["weights"]) != det):
                        raise RuntimeError(f"Invalid detection cache: {vid}")
                command("cache_dirfeat.py", "--est", inputs["names"]["direction"], "--dets", caches["test_dets"],
                        "--out", caches["test_dirfeat"], "--procs", 1)
                for vid in TEST_VIDS:
                    meta = read(paths.CACHE / caches["test_dirfeat"] / f"{vid}.json")
                    if (meta["det_run"] != caches["test_dets"] or meta["est_run"] != inputs["names"]["direction"]
                            or not meta["drop_oob"]):
                        raise RuntimeError(f"Invalid direction cache: {vid}")
                save(root / "test_started.json", dict(started=stamp, tracker_fps=25))
                result, _ = run_config("test", "TRK22_fixed", params, root=root, procs=procs, quiet=True, caches=caches)
    finally:
        command("dataset_snapshot.py", after)
        command("dataset_snapshot.py", before, after)
        if before.read_bytes() != after.read_bytes():
            raise RuntimeError("DATASET CHANGED during final evaluation")
    if result is not None:
        if not (root / "summary.json").exists():
            save(root / "summary.json", result)
            message = (f"\n{stamp}: user-requested final test of {inputs['names']['track']}, fixed TRK22; "
                       f"mean HOTA {result['mean_HOTA']:.4f}; summary: {root.relative_to(paths.WORK)}/summary.json. "
                       "Dataset unchanged; no test tuning.\n")
            for name in ("EXPERIMENTS.md", "RESEARCH_LOG.md"):
                with (paths.WORK / name).open("a") as stream:
                    stream.write(message)
        show(result)
        print("Result:", root / "summary.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--exp", choices=sorted(paths.VAST_FINAL_TEST_RUNS),
                           help="completed tracking experiment to evaluate, e.g. TRK34_vast-832_b16_dir14_s0")
    selection.add_argument("--det-batch", type=int, choices=sorted(paths.VAST_TEST_CACHES),
                           help="legacy selector for the 640-px batch-32 run (default when --exp is omitted)")
    ap.add_argument("--procs", type=int, default=2, help="CPU tracking workers; direction inference uses one GPU worker")
    a = ap.parse_args()
    if a.procs < 1:
        ap.error("--procs must be positive")
    if paths.WORK.is_relative_to(paths.DATA):
        raise ValueError("The output directory must be outside the source dataset")
    import fcntl  # Linux/WSL, matching setup_vast.sh's flock.
    paths.VAST_SETUP.mkdir(parents=True, exist_ok=True)
    with (paths.VAST_SETUP / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Setup, training or dataset download is already running") from None
        os.environ["SURGITRACK_DATA"] = str(paths.DATA)
        os.environ["SURGITRACK_WORK"] = str(paths.WORK)
        os.environ["YOLO_CONFIG_DIR"] = str(paths.VAST_SETUP / "ultralytics")
        os.environ["TORCH_HOME"] = str(paths.VAST_SETUP / "torch")
        evaluate(a.exp if a.exp else (a.det_batch or 32), a.procs)


if __name__ == "__main__":
    main()
