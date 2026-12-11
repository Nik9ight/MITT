"""Synthetic S3 restoration checks; no AWS account, dataset or GPU is used."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import restore_vast_direction as restore


def direction_fixture(folder):
    folder.mkdir(parents=True)
    (folder / "best.pt").write_bytes(b"synthetic DIR14 weights")
    (folder / "config.json").write_text(json.dumps(dict(
        name=restore.paths.VAST_REUSED_DIRECTION, batch=32, pad=0.5, resize="letterbox",
        attn="global", geom=False, balance="within_class")))
    (folder / "done.json").write_text(json.dumps(dict(name=restore.paths.VAST_REUSED_DIRECTION)))


class RestoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enterContext(patch.object(restore.paths, "DIR", root / "experiments/dir"))
        fixture = root / "fixture"
        direction_fixture(fixture)
        self.data = {name: (fixture / name).read_bytes() for name in restore.FILES}
        self.prefix = f"results/TRK30_vast-trk22_b32_s0/20261210/experiments/dir/{restore.paths.VAST_REUSED_DIRECTION}/"
        self.objects = [dict(Key=self.prefix + name, Size=len(data), ETag='"etag-' + name + '"',
                             LastModified="2026-12-10T10:00:00+00:00") for name, data in self.data.items()]
        self.folder = restore.paths.DIR / restore.paths.VAST_REUSED_DIRECTION
        self.enterContext(redirect_stdout(io.StringIO()))

    def fake_aws(self, args, **kwargs):
        self.assertEqual(kwargs["env"]["AWS_CLI_AUTO_PROMPT"], "off")
        if "list-objects-v2" in args:
            return json.dumps(dict(Contents=self.objects))
        key = args[args.index("--key") + 1]
        obj = next(obj for obj in self.objects if obj["Key"] == key)
        self.assertEqual(args[args.index("--if-match") + 1], obj["ETag"])
        Path(args[-1]).write_bytes(self.data[key.rsplit("/", 1)[-1]])
        return json.dumps(dict(ETag=obj["ETag"], VersionId="fixture-version"))

    def download(self):
        return restore.restore(["aws"], restore.paths.VAST_DIRECTION_S3_PREFIX)

    def test_complete_download_pins_files_and_rerun_does_not_overwrite(self):
        with patch.object(restore.subprocess, "check_output", side_effect=self.fake_aws) as aws:
            result = self.download()
            self.assertEqual(aws.call_count, 4)
            saved = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.folder.iterdir()}
            aws.reset_mock()
            self.assertEqual(self.download(), result)
            aws.assert_not_called()
            self.assertEqual(saved, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in self.folder.iterdir()})
        self.assertEqual(set(p.name for p in self.folder.iterdir()), {*restore.FILES, "restore.json"})
        (self.folder / "best.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "differ from the recorded"):
            restore.direction_inputs()

    def test_incomplete_newest_backup_is_rejected_without_falling_back(self):
        newer = {**self.objects[0], "Key": self.objects[0]["Key"].replace("20261210", "20261211"),
                 "LastModified": "2026-12-11T10:00:00+00:00"}
        with self.assertRaisesRegex(FileNotFoundError, "Newest DIR14 backup is incomplete"):
            restore.select_backup([*self.objects, newer])

    def test_failed_download_never_installs_partial_model(self):
        def fail(args, **kwargs):
            if "get-object" in args:
                raise subprocess.CalledProcessError(1, args)
            return self.fake_aws(args, **kwargs)

        with patch.object(restore.subprocess, "check_output", side_effect=fail):
            with self.assertRaises(subprocess.CalledProcessError):
                self.download()
        self.assertFalse(self.folder.exists())
        self.assertEqual(list(restore.paths.DIR.iterdir()), [])

    def test_wrong_model_config_is_rejected_before_installation(self):
        config = json.loads(self.data["config.json"])
        config["name"] = "DIR15_other"
        self.data["config.json"] = json.dumps(config).encode()
        self.objects[1]["Size"] = len(self.data["config.json"])
        with patch.object(restore.subprocess, "check_output", side_effect=self.fake_aws):
            with self.assertRaisesRegex(ValueError, "completed DIR14 recipe"):
                self.download()
        self.assertFalse(self.folder.exists())

    def test_existing_incomplete_model_is_preserved(self):
        self.folder.mkdir(parents=True)
        (self.folder / "best.pt").write_bytes(b"preserve existing output")
        with patch.object(restore.subprocess, "check_output") as aws:
            with self.assertRaises(FileNotFoundError):
                self.download()
            aws.assert_not_called()
        self.assertEqual((self.folder / "best.pt").read_bytes(), b"preserve existing output")

    def test_absent_checkpoint_is_reported(self):
        with self.assertRaisesRegex(FileNotFoundError, "No DIR14 best.pt"):
            restore.select_backup([])


if __name__ == "__main__":
    unittest.main()
