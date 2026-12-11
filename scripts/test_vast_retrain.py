"""Cloud portability and overwrite guards. Synthetic files only; no network/GPU/dataset access."""
import json
import io
import os
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import vast_retrain
from test_restore_vast_direction import direction_fixture

SCRIPTS = Path(__file__).resolve().parent


class CloudPreparationTests(unittest.TestCase):
    def test_relocated_data_uses_corrected_vid30_labels_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, work = Path(tmp) / "data with spaces", Path(tmp) / "cloud work"
            work.mkdir()
            for split, vid, identity in (("Training", "VID01", 1), ("Training", "VID31", 28),
                                          ("Validation", "VID30", 99), ("Validation", "VID110", 7)):
                vd = data / split / vid
                (vd / "Frames").mkdir(parents=True)
                (vd / "Frames" / "000001.png").write_bytes(b"synthetic placeholder; no image decoding")
                label = dict(video=dict(width=854, height=480), annotations={"1": [
                    dict(tool_bbox=[0.1, 0.2, 0.3, 0.4], instrument=2, operator=1,
                         intraoperative_track=identity, intracorporeal_track=identity, visibility_track=identity)]})
                (vd / f"{vid}.json").write_text(json.dumps(label))
            env = {**os.environ, "SURGITRACK_DATA": str(data), "SURGITRACK_WORK": str(work)}

            def run(script, *args):
                return subprocess.run([sys.executable, "-B", str(SCRIPTS / script), *map(str, args)],
                                      env=env, check=True, text=True, capture_output=True).stdout

            run("dataset_snapshot.py", work / "before.tsv")
            run("build_yolo.py")
            yolo = work / "data_prep/yolo_datasets/YD2_remap"
            train = list((yolo / "images/train").glob("*.png"))
            self.assertEqual([p.name for p in train], ["VID01_000001.png"])
            self.assertEqual((yolo / "images/val/VID30_000001.png").resolve(),
                             (data / "Validation/VID30/Frames/000001.png").resolve())
            run("convert_gt.py", "--splits", "val")
            gt = work / "data_prep/gt_mot/CholecTrack20-intraoperative-val/VID30/gt/gt.txt"
            self.assertEqual(gt.read_text().split(",")[1], "28")
            self.assertFalse((work / "data_prep/gt_mot/CholecTrack20-intraoperative-test").exists())
            run("dataset_snapshot.py", work / "after.tsv")
            self.assertIn("DATASET UNCHANGED", run("dataset_snapshot.py", work / "before.tsv", work / "after.tsv"))

    def test_snapshot_rejects_missing_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "SURGITRACK_DATA": str(Path(tmp) / "missing")}
            result = subprocess.run([sys.executable, "-B", str(SCRIPTS / "dataset_snapshot.py"), str(Path(tmp) / "out.tsv")],
                                    env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Dataset directory does not exist", result.stderr)

    def test_partial_upload_cannot_start_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            (data / "Training").mkdir(parents=True)
            with patch.object(vast_retrain.paths, "DATA", data), patch.object(vast_retrain.paths, "WORK", Path(tmp) / "work"):
                with self.assertRaisesRegex(ValueError, "expected 9 usable videos"):
                    vast_retrain.preflight()


class TrainingGuardTests(unittest.TestCase):
    def test_existing_incomplete_run_is_never_restarted_silently(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch.object(vast_retrain, "command") as run:
                with self.assertRaisesRegex(RuntimeError, "resumable checkpoint"):
                    vast_retrain.train("direction", folder, folder / "ckpt.pt", folder / "best.pt", [], True)
                run.assert_not_called()

    def test_completed_stage_requires_weights_and_then_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "done.json").write_text("{}")
            with patch.object(vast_retrain, "command") as run:
                with self.assertRaises(FileNotFoundError):
                    vast_retrain.train("direction", folder, folder / "ckpt.pt", folder / "best.pt", [], True)
                (folder / "best.pt").write_bytes(b"synthetic checkpoint")
                vast_retrain.train("direction", folder, folder / "ckpt.pt", folder / "best.pt", [], True)
                run.assert_not_called()

    def test_resume_uses_checkpoint_and_keeps_requested_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "ckpt.pt").write_bytes(b"synthetic checkpoint")

            def finish(*args):
                (folder / "best.pt").write_bytes(b"synthetic checkpoint")
                (folder / "done.json").write_text("{}")

            with patch.object(vast_retrain, "command", side_effect=finish) as run:
                vast_retrain.train("direction", folder, folder / "ckpt.pt", folder / "best.pt", ["--batch", "32"], True)
                run.assert_called_once_with("train_direction.py", "--batch", "32", "--resume")


class BatchSelectionTests(unittest.TestCase):
    """Exercise the real runner/manifest with fake training and evaluation subprocesses."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        locations = dict(WORK=self.work, DATA=self.work / "dataset", SCRIPTS=self.work / "scripts",
                         DET=self.work / "experiments/det", DIR=self.work / "experiments/dir",
                         CACHE=self.work / "experiments/cache", TRACK=self.work / "experiments/track",
                         PRETRAINED=self.work / "external/pretrained", TRACKEVAL=self.work / "external/TrackEval",
                         VAST_SETUP=self.work / ".vast")
        for name, folder in locations.items():
            folder.mkdir(parents=True, exist_ok=True)
            self.enterContext(patch.object(vast_retrain.paths, name, folder))
        (self.work / "setup_vast.sh").write_text("fixture")
        (self.work / "requirements.txt").write_text("fixture")
        (locations["VAST_SETUP"] / "environment.txt").write_text("fixture")
        (locations["PRETRAINED"] / "yolo11l.pt").write_bytes(b"generic pretrained fixture")
        selection = locations["TRACK"] / "TRK22_lost-sec_valsel/selection.json"
        selection.parent.mkdir()
        selection.write_text(json.dumps(dict(pipeline_params={"lost_sec": 7}, winner_val={})))
        self.enterContext(patch.object(vast_retrain, "preflight"))
        self.commands = self.enterContext(patch.object(vast_retrain, "command", side_effect=self.fake_command))
        evaluator = SimpleNamespace(default_caches=lambda: {}, run_config=lambda *a, **kw: ({"mean_HOTA": 67.0}, None))
        self.enterContext(patch.dict(sys.modules, {"run_hbgm": evaluator}))

    def fake_command(self, script, *args):
        def option(key):
            return args[args.index(key) + 1]

        if script == "dataset_snapshot.py" and len(args) == 1:
            Path(args[0]).write_text("unchanged synthetic dataset\n")
        elif script in ("train_det.py", "train_direction.py"):
            detector = script == "train_det.py"
            folder = (vast_retrain.paths.DET if detector else vast_retrain.paths.DIR) / option("--name")
            weights = folder / "weights" if detector else folder
            weights.mkdir(parents=True)
            (weights / "best.pt").write_bytes(b"trained synthetic weights")
            (folder / "done.json").write_text("{}")
            if not detector:
                (folder / "config.json").write_text("{}")
        elif script == "cache_val.py":
            folder = vast_retrain.paths.CACHE / option("--out")
            folder.mkdir(parents=True)
            for vid in ("VID110", "VID30"):
                (folder / f"{vid}.npz").write_bytes(b"synthetic cache")

    def run_main(self, *args):
        with patch.object(sys, "argv", ["vast_retrain.py", *args]), redirect_stdout(io.StringIO()):
            vast_retrain.main()

    def test_default_and_batch32_use_distinct_outputs_and_actual_requested_batches(self):
        self.run_main()
        old = vast_retrain.paths.DET / vast_retrain.paths.VAST_RUNS[16]["det"] / "weights/best.pt"
        before = old.read_bytes(), old.stat().st_mtime_ns
        self.run_main("--det-batch", "32")
        self.assertEqual((old.read_bytes(), old.stat().st_mtime_ns), before)
        detector_calls = [c.args for c in self.commands.call_args_list if c.args[0] == "train_det.py"]
        direction_calls = [c.args for c in self.commands.call_args_list if c.args[0] == "train_direction.py"]
        self.assertEqual([str(a[a.index("--batch") + 1]) for a in detector_calls], ["16", "32"])
        self.assertEqual([str(a[a.index("--batch") + 1]) for a in direction_calls], ["32", "32"])
        for batch, names in vast_retrain.paths.VAST_RUNS.items():
            root = vast_retrain.paths.TRACK / names["track"]
            for filename in ("manifest.json", "summary.json"):
                record = json.loads((root / filename).read_text())
                self.assertEqual(record["training"], dict(detector_imgsz=640, detector_batch=batch, direction_batch=32))
                self.assertEqual(record["names"], names)
        with self.assertRaises(FileExistsError):
            self.run_main("--det-batch", "32")

    def test_batch32_resume_requires_unchanged_batch_manifest(self):
        self.run_main("--det-batch", "32")
        self.commands.reset_mock()
        self.run_main("--det-batch", "32", "--resume")
        self.assertFalse(any(c.args[0].startswith("train_") for c in self.commands.call_args_list))
        record = vast_retrain.paths.TRACK / vast_retrain.paths.VAST_RUNS[32]["track"] / "manifest.json"
        manifest = json.loads(record.read_text())
        manifest["training"]["detector_batch"] = 16
        record.write_text(json.dumps(manifest))
        self.commands.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "same dataset path, source, environment"):
            self.run_main("--det-batch", "32", "--resume")
        self.commands.assert_not_called()

    def test_832_trains_both_models_and_preserves_previous_outputs(self):
        self.run_main("--det-batch", "32")
        old = vast_retrain.paths.VAST_RUNS[32]
        old_folders = (vast_retrain.paths.DET / old["det"], vast_retrain.paths.DIR / old["direction"],
                       vast_retrain.paths.TRACK / old["track"], vast_retrain.paths.CACHE / old["cache"])
        saved = {p: (p.read_bytes(), p.stat().st_mtime_ns) for folder in old_folders
                 for p in folder.rglob("*") if p.is_file()}
        self.commands.reset_mock()
        self.run_main("--det-imgsz", "832", "--det-batch", "16")
        for p, before in saved.items():
            self.assertEqual((p.read_bytes(), p.stat().st_mtime_ns), before)
        calls = [c.args for c in self.commands.call_args_list]
        names = vast_retrain.paths.VAST_TRAIN_RUNS[(832, 16)]
        direction = next(c for c in calls if c[0] == "train_direction.py")
        self.assertEqual(direction[direction.index("--name") + 1], names["direction"])
        self.assertEqual(direction[direction.index("--batch") + 1], "32")
        self.assertNotIn("--resume", direction)
        self.assertNotEqual(names["direction"], old["direction"])
        detector = next(c for c in calls if c[0] == "train_det.py")
        cache = next(c for c in calls if c[0] == "cache_val.py")
        self.assertEqual(detector[detector.index("--imgsz") + 1], 832)
        self.assertEqual(detector[detector.index("--batch") + 1], 16)
        self.assertEqual(detector[detector.index("--model") + 1], vast_retrain.paths.PRETRAINED / "yolo11l.pt")
        self.assertEqual(cache[cache.index("--imgsz") + 1], 832)
        self.assertEqual(cache[cache.index("--est") + 1], names["direction"])
        self.assertFalse(any("test" == str(a) for c in calls for a in c))
        for filename in ("manifest.json", "summary.json"):
            record = json.loads((vast_retrain.paths.TRACK / names["track"] / filename).read_text())
            self.assertEqual(record["training"], dict(detector_imgsz=832, detector_batch=16, direction_batch=32))
            self.assertEqual(record["names"], names)
        cache_record = json.loads((vast_retrain.paths.CACHE / names["cache"] / "inputs.json").read_text())
        self.assertEqual(cache_record["imgsz"], 832)
        self.commands.reset_mock()
        self.run_main("--det-imgsz", "832", "--det-batch", "16", "--resume")
        self.assertFalse(any(c.args[0].startswith("train_") for c in self.commands.call_args_list))
        with self.assertRaises(FileExistsError):
            self.run_main("--det-imgsz", "832", "--det-batch", "16")

    def test_832_runs_on_fresh_instance_without_previous_experiments(self):
        self.run_main("--det-imgsz", "832", "--det-batch", "16")
        names = vast_retrain.paths.VAST_TRAIN_RUNS[(832, 16)]
        self.assertTrue((vast_retrain.paths.TRACK / names["track"] / "summary.json").is_file())
        trained = [c.args for c in self.commands.call_args_list if c.args[0].startswith("train_")]
        self.assertEqual([c[0] for c in trained], ["train_det.py", "train_direction.py"])
        self.assertFalse(any("--resume" in c for c in trained))
        for old in vast_retrain.paths.VAST_RUNS.values():
            self.assertFalse((vast_retrain.paths.TRACK / old["track"]).exists())
            self.assertFalse((vast_retrain.paths.DIR / old["direction"]).exists())

    def test_832_stops_on_detector_failure_without_retry_or_direction_training(self):
        def fail_detector(script, *args):
            if script == "train_det.py":
                raise subprocess.CalledProcessError(3, script)
            self.fake_command(script, *args)

        self.commands.side_effect = fail_detector
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_main("--det-imgsz", "832", "--det-batch", "16")
        calls = [c.args for c in self.commands.call_args_list]
        self.assertEqual(sum(c[0] == "train_det.py" for c in calls), 1)
        self.assertFalse(any(c[0] in ("train_direction.py", "cache_val.py") for c in calls))
        self.assertEqual(calls[-1][0], "dataset_snapshot.py")
        names = vast_retrain.paths.VAST_TRAIN_RUNS[(832, 16)]
        self.assertFalse((vast_retrain.paths.TRACK / names["track"] / "summary.json").exists())

    def test_832_resume_requires_recorded_resolution(self):
        self.run_main("--det-imgsz", "832", "--det-batch", "16")
        record = vast_retrain.paths.TRACK / vast_retrain.paths.VAST_TRAIN_RUNS[(832, 16)]["track"] / "manifest.json"
        manifest = json.loads(record.read_text())
        manifest["training"]["detector_imgsz"] = 640
        record.write_text(json.dumps(manifest))
        self.commands.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "same dataset path, source, environment"):
            self.run_main("--det-imgsz", "832", "--det-batch", "16", "--resume")
        self.commands.assert_not_called()

    def test_unregistered_832_batch32_cannot_start(self):
        with patch.object(vast_retrain, "preflight") as preflight, redirect_stdout(io.StringIO()):
            from contextlib import redirect_stderr
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_main("--det-imgsz", "832", "--det-batch", "32")
            preflight.assert_not_called()
        self.commands.assert_not_called()

    def test_reuse_dir14_trains_both_resolutions_without_touching_direction(self):
        folder = vast_retrain.paths.DIR / vast_retrain.paths.VAST_REUSED_DIRECTION
        direction_fixture(folder)
        saved = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}
        for size in (640, 832):
            self.commands.reset_mock()
            self.run_main("--reuse-dir14", "--det-imgsz", str(size), "--det-batch", "16")
            calls = [c.args for c in self.commands.call_args_list]
            self.assertFalse(any(c[0] == "train_direction.py" for c in calls))
            det = next(c for c in calls if c[0] == "train_det.py")
            self.assertEqual(det[det.index("--imgsz") + 1], size)
            self.assertEqual(det[det.index("--batch") + 1], 16)
            cache = next(c for c in calls if c[0] == "cache_val.py")
            self.assertEqual(cache[cache.index("--est") + 1], folder.name)
            self.assertEqual(cache[cache.index("--imgsz") + 1], size)
            names = vast_retrain.paths.VAST_REUSE_RUNS[(size, 16)]
            record = json.loads((vast_retrain.paths.TRACK / names["track"] / "manifest.json").read_text())
            self.assertEqual(record["direction_source"], vast_retrain.direction_inputs())
            self.commands.reset_mock()
            self.run_main("--reuse-dir14", "--det-imgsz", str(size), "--resume")
            self.assertFalse(any(c.args[0].startswith("train_") for c in self.commands.call_args_list))
        self.assertEqual(saved, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()})

    def test_reuse_missing_weights_cannot_start_detector(self):
        with self.assertRaisesRegex(FileNotFoundError, "Missing DIR14 artifact"):
            self.run_main("--reuse-dir14", "--det-imgsz", "832")
        self.commands.assert_not_called()
        names = vast_retrain.paths.VAST_REUSE_RUNS[(832, 16)]
        self.assertFalse((vast_retrain.paths.TRACK / names["track"]).exists())

    def test_reuse_resume_rejects_changed_direction_checkpoint(self):
        folder = vast_retrain.paths.DIR / vast_retrain.paths.VAST_REUSED_DIRECTION
        direction_fixture(folder)
        self.run_main("--reuse-dir14", "--det-imgsz", "832")
        (folder / "best.pt").write_bytes(b"other checkpoint")
        self.commands.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "same dataset path, source, environment"):
            self.run_main("--reuse-dir14", "--det-imgsz", "832", "--resume")
        self.commands.assert_not_called()

    def test_reuse_rejects_checkpoint_change_during_detector_training(self):
        folder = vast_retrain.paths.DIR / vast_retrain.paths.VAST_REUSED_DIRECTION
        direction_fixture(folder)

        def change(script, *args):
            self.fake_command(script, *args)
            if script == "train_det.py":
                (folder / "best.pt").write_bytes(b"changed during training")

        self.commands.side_effect = change
        with self.assertRaisesRegex(RuntimeError, "DIR14 changed during detector training"):
            self.run_main("--reuse-dir14", "--det-imgsz", "832")
        self.assertFalse(any(c.args[0] in ("train_direction.py", "cache_val.py") for c in self.commands.call_args_list))

    def test_reuse_rejects_batch32_before_dataset_access(self):
        from contextlib import redirect_stderr
        with patch.object(vast_retrain, "preflight") as preflight, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                self.run_main("--reuse-dir14", "--det-batch", "32")
            preflight.assert_not_called()
        self.commands.assert_not_called()


if __name__ == "__main__":
    unittest.main()
