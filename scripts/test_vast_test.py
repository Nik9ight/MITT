"""Synthetic final-evaluation guard checks; no real dataset, network, GPU or held-out scores."""
import hashlib
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import vast_test


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        for key, suffix in (("WORK", ""), ("DATA", "dataset"), ("CACHE", "experiments/cache"),
                            ("OOB", "data_prep/oob")):
            folder = self.work / suffix
            folder.mkdir(parents=True, exist_ok=True)
            self.enterContext(patch.object(vast_test.paths, key, folder))
        self.parent = self.work / "experiments/track/TRK30_fixture"
        self.parent.mkdir(parents=True)
        self.root = self.parent / "final_test"
        self.det = self.work / "experiments/det/DET18_fixture/weights/best.pt"
        self.inputs = dict(params={"lost_sec": 7}, names=dict(track="TRK30_fixture", direction="DIR14_fixture"),
                           weights=dict(imgsz=640),
                           caches=dict(val="CACHE38_fixture", test_dets="CACHE39_fixture", test_dirfeat="CACHE40_fixture"))
        self.enterContext(patch.object(vast_test, "training_inputs", return_value=(
            self.parent, self.det, {"mean_HOTA": 65.5}, self.inputs)))
        self.enterContext(patch.object(vast_test, "preflight_videos", return_value={v: 100 for v in vast_test.TEST_VIDS}))
        self.commands = self.enterContext(patch.object(vast_test, "command", side_effect=self.command))
        self.result = dict(mean_HOTA=50.0, **{p: dict(HOTA=50.0, IDF1=60.0) for p in vast_test.PERSP})
        self.calls = []
        self.gate = 65.5
        self.changed = False
        self.enterContext(patch.dict(sys.modules, {"run_hbgm": SimpleNamespace(run_config=self.run_config)}))

    def run_config(self, split, name, params, **kwargs):
        self.calls.append((split, params, kwargs))
        return ({"mean_HOTA": self.gate} if split == "val" else self.result), {}

    def command(self, script, *args):
        def option(key):
            return args[args.index(key) + 1]

        if script == "dataset_snapshot.py" and len(args) == 1:
            is_after = Path(args[0]).name.startswith("after-")
            Path(args[0]).write_text("changed" if self.changed and is_after else "unchanged")
        elif script == "find_oob.py":
            for vid in vast_test.TEST_VIDS:
                vast_test.save(vast_test.paths.OOB / f"{vid}.json", dict(n_frames=100))
        elif script in ("cache_dets.py", "cache_dirfeat.py"):
            folder = vast_test.paths.CACHE / option("--out")
            folder.mkdir(parents=True, exist_ok=True)
            for vid in vast_test.TEST_VIDS:
                if script == "cache_dets.py":
                    meta = dict(frames_decoded=100, iou=0.3, conf=0.01, imgsz=args[1], weights=str(self.det))
                else:
                    meta = dict(det_run=self.inputs["caches"]["test_dets"], est_run="DIR14_fixture", drop_oob=True)
                vast_test.save(folder / f"{vid}.json", meta)
                (folder / f"{vid}.npz").write_bytes(b"fixture")

    def run_eval(self):
        with redirect_stdout(io.StringIO()):
            vast_test.evaluate(32, 2)

    def test_frozen_settings_and_new_caches_then_completed_run_is_not_rescored(self):
        self.run_eval()
        self.assertEqual([c[0] for c in self.calls], ["val", "test"])
        self.assertEqual(self.calls[-1][1], {"lost_sec": 7})
        self.assertEqual(self.calls[-1][2]["caches"], self.inputs["caches"])
        direction = next(c.args for c in self.commands.call_args_list if c.args[0] == "cache_dirfeat.py")
        self.assertEqual(direction[-2:], ("--procs", 1))
        self.calls.clear()
        self.run_eval()
        self.assertEqual(self.calls, [])
        self.assertEqual(vast_test.read(self.root / "summary.json"), self.result)

    def test_failed_val_gate_never_touches_test_caches_or_scores(self):
        self.gate = 65.0
        with self.assertRaisesRegex(RuntimeError, "Val gate failed"):
            self.run_eval()
        self.assertEqual([c[0] for c in self.calls], ["val"])
        self.assertFalse(any(c.args[0].startswith("cache_") for c in self.commands.call_args_list))
        self.assertFalse((self.root / "test_started.json").exists())

    def test_high_resolution_test_inference_uses_832_and_its_own_caches(self):
        self.inputs["weights"]["imgsz"] = 832
        self.inputs["caches"].update(test_dets="CACHE45_fixture", test_dirfeat="CACHE46_fixture")
        self.run_eval()
        detector = next(c.args for c in self.commands.call_args_list if c.args[0] == "cache_dets.py")
        self.assertEqual(detector[2], 832)
        self.assertEqual(detector[-1], "CACHE45_fixture")
        self.assertEqual(self.calls[-1][2]["caches"]["test_dirfeat"], "CACHE46_fixture")

    def test_wrong_cached_resolution_blocks_test_scoring(self):
        original = self.command

        def wrong_resolution(script, *args):
            original(script, *args)
            if script == "cache_dets.py":
                record = vast_test.paths.CACHE / self.inputs["caches"]["test_dets"] / "VID01.json"
                meta = vast_test.read(record)
                meta["imgsz"] = 640
                vast_test.save(record, meta)

        self.inputs["weights"]["imgsz"] = 832
        self.commands.side_effect = wrong_resolution
        with self.assertRaisesRegex(RuntimeError, "Invalid detection cache"):
            self.run_eval()
        self.assertEqual([c[0] for c in self.calls], ["val"])

    def test_existing_unregistered_cache_is_not_reused(self):
        (vast_test.paths.CACHE / self.inputs["caches"]["test_dets"]).mkdir()
        with self.assertRaises(FileExistsError):
            self.run_eval()
        self.assertEqual(self.calls, [])

    def test_changed_inputs_refuse_saved_score(self):
        self.run_eval()
        self.inputs["params"]["lost_sec"] = 8
        self.calls.clear()
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            self.run_eval()
        self.assertEqual(self.calls, [])

    def test_snapshot_change_prevents_success_summary(self):
        self.changed = True
        with self.assertRaisesRegex(RuntimeError, "DATASET CHANGED"):
            self.run_eval()
        self.assertFalse((self.root / "summary.json").exists())

    def test_saved_raw_score_is_recovered_without_test_rerun(self):
        self.root.mkdir()
        vast_test.save(self.root / "manifest.json", self.inputs)
        raw = self.root / "results/test/TRK22_fixed.json"
        raw.parent.mkdir(parents=True)
        vast_test.save(raw, self.result)
        vast_test.save(self.root / "test_started.json", {})
        self.run_eval()
        self.assertEqual([c[0] for c in self.calls], ["val"])
        self.assertEqual(vast_test.read(self.root / "summary.json"), self.result)

    def test_interrupted_scoring_without_result_is_not_silently_repeated(self):
        self.root.mkdir()
        vast_test.save(self.root / "manifest.json", self.inputs)
        vast_test.save(self.root / "test_started.json", {})
        with self.assertRaisesRegex(RuntimeError, "interrupted without a saved score"):
            self.run_eval()
        self.assertEqual([c[0] for c in self.calls], ["val"])

    def test_orphan_cache_array_is_preserved_for_rebuild(self):
        folder = vast_test.paths.CACHE / "partial"
        folder.mkdir()
        array = folder / "VID01.npz"
        array.write_bytes(b"orphan")
        vast_test.preserve_incomplete(folder)
        self.assertFalse(array.exists())
        self.assertEqual(next(folder.glob("VID01.incomplete-*.npz")).read_bytes(), b"orphan")


class InputGuardTests(unittest.TestCase):
    def setup_training(self, high_resolution=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name)
        for key, suffix in (("WORK", ""), ("DATA", "dataset"), ("TRACK", "experiments/track"),
                            ("DET", "experiments/det"), ("DIR", "experiments/dir"),
                            ("CACHE", "experiments/cache"), ("SCRIPTS", "scripts"),
                            ("TRACKEVAL", "external/TrackEval")):
            folder = work / suffix
            folder.mkdir(parents=True, exist_ok=True)
            self.enterContext(patch.object(vast_test.paths, key, folder))
        paths = vast_test.paths
        names = paths.VAST_REUSE_RUNS[(832, 16)] if high_resolution else paths.VAST_RUNS[32]
        training = dict(detector_batch=16, detector_imgsz=832) if high_resolution else dict(detector_batch=32)
        parent = paths.TRACK / names["track"]
        parent.mkdir()
        selection = paths.TRACK / "TRK22_lost-sec_valsel/selection.json"
        selection.parent.mkdir()
        vast_test.save(selection, dict(pipeline_params={"lost_sec": 7}))
        hashes = {}
        for name in ("direction_model.py", "train_direction.py", "crops.py", "hbgm.py", "stitch.py",
                     "run_hbgm.py", "run_eval.py", "dets.py", "labels.py", "convert_gt.py", "find_oob.py"):
            source = paths.SCRIPTS / name
            source.write_text("fixture")
            hashes[f"scripts/{name}"] = vast_test.digest(source)
        det = paths.DET / names["det"]
        direction = paths.DIR / names["direction"]
        (det / "weights").mkdir(parents=True)
        direction.mkdir(parents=True)
        for folder in (det, direction):
            vast_test.save(folder / "done.json", {})
        (det / "weights/best.pt").write_bytes(b"det")
        (direction / "best.pt").write_bytes(b"dir")
        vast_test.save(direction / "config.json", {})
        cache = paths.CACHE / names["cache"]
        cache.mkdir()
        for vid in ("VID110", "VID30"):
            (cache / f"{vid}.npz").write_bytes(b"fixture")
        vast_test.save(cache / "inputs.json", dict(detector_sha256=vast_test.digest(det / "weights/best.pt"),
                       direction_sha256=vast_test.digest(direction / "best.pt"),
                       imgsz=training.get("detector_imgsz", 640), nms_iou=0.3))
        vast_test.save(parent / "summary.json", dict(split="val", names=names,
                       training=training, mean_HOTA=65.5))
        vast_test.save(parent / "manifest.json", dict(names=names, data=str(paths.DATA),
                       training=training,
                       pipeline_params={"lost_sec": 7}, source_sha256=hashes,
                       environment_sha256=hashlib.sha256(b"fixture freeze\n").hexdigest(), trackeval_sha256={}))
        if high_resolution:
            manifest = vast_test.read(parent / "manifest.json")
            manifest["direction_source"] = dict(direction=names["direction"],
                sha256={name: vast_test.digest(direction / name) for name in ("best.pt", "config.json", "done.json")})
            vast_test.save(parent / "manifest.json", manifest)
        self.enterContext(patch.object(vast_test.subprocess, "check_output", return_value=b"fixture freeze\n"))
        return parent, det

    def test_training_provenance_accepts_completed_matching_run(self):
        parent, det = self.setup_training()
        actual, weights, summary, inputs = vast_test.training_inputs(32)
        self.assertEqual(actual, parent)
        self.assertEqual(weights, det / "weights/best.pt")
        self.assertEqual(summary["mean_HOTA"], 65.5)
        self.assertEqual(inputs["params"], {"lost_sec": 7})
        self.assertEqual(inputs["caches"], {**vast_test.paths.VAST_TEST_CACHES[32],
                                           "val": vast_test.paths.VAST_RUNS[32]["cache"]})

    def test_weights_changed_since_validation_are_rejected(self):
        _, det = self.setup_training()
        (det / "weights/best.pt").write_bytes(b"different detector")
        with self.assertRaisesRegex(RuntimeError, "Weights do not match"):
            vast_test.training_inputs(32)

    def test_trk34_selects_det22_at_832_with_separate_test_caches(self):
        parent, det = self.setup_training(high_resolution=True)
        _, weights, _, inputs = vast_test.training_inputs(parent.name)
        self.assertEqual(weights, det / "weights/best.pt")
        self.assertTrue(det.name.startswith("DET22_"))
        self.assertEqual(inputs["weights"]["imgsz"], 832)
        self.assertTrue(inputs["caches"]["test_dets"].startswith("CACHE45_"))
        self.assertTrue(inputs["caches"]["test_dirfeat"].startswith("CACHE46_"))

    def test_trk34_rejects_changed_reused_direction_config(self):
        parent, _ = self.setup_training(high_resolution=True)
        folder = vast_test.paths.DIR / vast_test.paths.VAST_REUSED_DIRECTION
        vast_test.save(folder / "config.json", dict(pad=1.0))
        with self.assertRaisesRegex(RuntimeError, "Reused direction artifacts differ"):
            vast_test.training_inputs(parent.name)

    def test_trk34_rejects_training_resolution_mismatch(self):
        parent, _ = self.setup_training(high_resolution=True)
        manifest = vast_test.read(parent / "manifest.json")
        manifest["training"]["detector_imgsz"] = 640
        vast_test.save(parent / "manifest.json", manifest)
        with self.assertRaisesRegex(RuntimeError, "batch/resolution differs"):
            vast_test.training_inputs(parent.name)

    def test_cli_selects_trk34_without_falling_back_to_batch32(self):
        parent, _ = self.setup_training(high_resolution=True)
        with patch.object(sys, "argv", ["vast_test.py", "--exp", parent.name]), \
                patch.object(vast_test.paths, "VAST_SETUP", vast_test.paths.WORK / ".vast"), \
                patch.dict(vast_test.os.environ), patch.object(vast_test, "evaluate") as evaluate:
            vast_test.main()
            evaluate.assert_called_once_with(parent.name, 2)

    def test_cli_rejects_ambiguous_experiment_and_batch_selectors(self):
        exp = vast_test.paths.VAST_REUSE_RUNS[(832, 16)]["track"]
        with patch.object(sys, "argv", ["vast_test.py", "--exp", exp, "--det-batch", "32"]), \
                redirect_stderr(io.StringIO()), patch.object(vast_test, "evaluate") as evaluate:
            with self.assertRaises(SystemExit):
                vast_test.main()
            evaluate.assert_not_called()

    def test_tracking_code_changed_since_validation_is_rejected(self):
        self.setup_training()
        (vast_test.paths.SCRIPTS / "hbgm.py").write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "code changed since validation"):
            vast_test.training_inputs(32)

    def test_changed_environment_is_rejected(self):
        self.setup_training()
        with patch.object(vast_test.subprocess, "check_output", return_value=b"changed freeze\n"):
            with self.assertRaisesRegex(RuntimeError, "Python environment differs"):
                vast_test.training_inputs(32)

    def test_video_preflight_uses_configured_dataset_and_rejects_truncated_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            for vid in vast_test.TEST_VIDS:
                folder = data / "Testing" / vid
                folder.mkdir(parents=True)
                vast_test.save(folder / f"{vid}.json", dict(annotations={"80000": []}))
            cap = SimpleNamespace(isOpened=lambda: True, release=lambda: None,
                                  get=lambda key: 25 if key == 2 else 80000)
            cv2 = SimpleNamespace(VideoCapture=lambda path: cap, CAP_PROP_FRAME_COUNT=1, CAP_PROP_FPS=2)
            with patch.object(vast_test.paths, "DATA", data), patch.dict(sys.modules, {"cv2": cv2}):
                with self.assertRaisesRegex(RuntimeError, "does not cover"):
                    vast_test.preflight_videos()


if __name__ == "__main__":
    unittest.main()
