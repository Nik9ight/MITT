"""Exercise the downloader with a fake AWS CLI; never accesses S3 or user credentials."""
import json
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

SOURCE = Path(__file__).resolve().parents[1] / "download_dataset_s3.sh"


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.project = self.root / "project with spaces"
        self.project.mkdir()
        shutil.copy2(SOURCE, self.project / SOURCE.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.trace = self.root / "aws-calls.jsonl"
        fixture = self.bin / "aws_fixture.py"
        fixture.write_text('''import json, os, sys
from pathlib import Path
a = sys.argv[1:]
with open(os.environ["FAKE_AWS_TRACE"], "a") as f:
    f.write(json.dumps(a) + "\\n")
if a == ["--version"]:
    print("aws-cli/2.42.7 test fixture")
elif "s3api" in a:
    if os.environ.get("FAKE_AUTH_FAILURE"):
        print("AccessDenied", file=sys.stderr)
        sys.exit(254)
    print(0 if os.environ.get("FAKE_EMPTY_PREFIX") else 1)
elif "sync" in a:
    if "--dryrun" in a:
        if os.environ.get("FAKE_PENDING"):
            print("(dryrun) download: S3 object to local file")
    elif os.environ.get("FAKE_DOWNLOAD_FAILURE"):
        sys.exit(7)
else:
    raise SystemExit("Unexpected AWS invocation")
''')
        aws = self.bin / "aws"
        aws.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(fixture))} "$@"\n')
        aws.chmod(0o755)
        flock = self.bin / "flock"
        flock.write_text('#!/bin/sh\nexit "${FAKE_LOCK_FAILURE:-0}"\n')
        flock.chmod(0o755)
        self.env = {**os.environ, "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
                    "FAKE_AWS_TRACE": str(self.trace)}
        self.dest = self.root / "dataset with spaces"

    def run_script(self, *args, **env):
        return subprocess.run(["bash", str(self.project / SOURCE.name), "--loose", "--dest", str(self.dest), *args],
                              env={**self.env, **env}, text=True, capture_output=True)

    def calls(self):
        return [json.loads(line) for line in self.trace.read_text().splitlines()] if self.trace.exists() else []

    def test_dry_run_preserves_filters_profile_and_paths(self):
        result = self.run_script("--dry-run", "--train-val-only", "--profile", "research", "--region", "ap-south-1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        sync = next(a for a in self.calls() if "sync" in a)
        self.assertEqual(sync[:4], ["--profile", "research", "--region", "ap-south-1"])
        self.assertIn("s3://imran-cse499b/datasets/cholectrack20/", sync)
        self.assertIn(str(self.dest.resolve()), sync)
        self.assertEqual(sync[-7:], ["--exclude", "*", "--include", "Training/*", "--include", "Validation/*", "--dryrun"])
        self.assertNotIn("--delete", sync)
        self.assertFalse(self.dest.exists())

    def test_default_download_selects_entire_prefix(self):
        result = self.run_script("--dry-run")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        sync = next(a for a in self.calls() if "sync" in a)
        self.assertNotIn("--exclude", sync)
        self.assertNotIn("--delete", sync)

    def test_auth_failure_stops_before_transfer(self):
        result = self.run_script(FAKE_AUTH_FAILURE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any("sync" in a for a in self.calls()))

    def test_empty_prefix_stops_before_transfer(self):
        result = self.run_script(FAKE_EMPTY_PREFIX="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any("sync" in a for a in self.calls()))

    def test_failed_transfer_is_not_reported_as_complete(self):
        result = self.run_script(FAKE_DOWNLOAD_FAILURE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Download complete", result.stdout)
        self.assertEqual(sum("sync" in a for a in self.calls()), 1)

    def test_remaining_transfers_fail_verification(self):
        result = self.run_script(FAKE_PENDING="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Files are still pending", result.stdout + result.stderr)

    def test_missing_vid31_annotation_fails_verification(self):
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing corrected VID30 annotations", result.stdout + result.stderr)

    def test_active_training_lock_prevents_aws_access(self):
        result = self.run_script(FAKE_LOCK_FAILURE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.calls(), [])


class ZipDownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_dir = tempfile.TemporaryDirectory()
        cls.archive = Path(cls.fixture_dir.name) / "fixture.zip"
        with zipfile.ZipFile(cls.archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for split, videos in (("Training", [(f"VID{i:02d}", 14223 if i == 1 else 1) for i in range(1, 10)]),
                                  ("Validation", [("VID30", 2717), ("VID110", 1713)])):
                for vid, count in videos:
                    annotations = {str(i): [] for i in range(1, count + 1)}
                    label = "Training/VID31/VID31.json" if vid == "VID30" else f"{split}/{vid}/{vid}.json"
                    z.writestr("cholectrack20/" + label, json.dumps({"annotations": annotations}))
                    for i in range(1, count + 1):
                        z.writestr(f"cholectrack20/{split}/{vid}/Frames/{i:06d}.png", b"synthetic frame")
            z.writestr("cholectrack20/Testing/VID_TEST/example.txt", "held-out file; no scoring")

    @classmethod
    def tearDownClass(cls):
        cls.fixture_dir.cleanup()

    def setUp(self):
        DownloadTests.setUp(self)
        self.env["FAKE_ZIP"] = str(self.archive)
        (self.bin / "aws_fixture.py").write_text('''import hashlib, json, os, shutil, sys
from pathlib import Path
a = sys.argv[1:]
with open(os.environ["FAKE_AWS_TRACE"], "a") as f:
    f.write(json.dumps(a) + "\\n")
archive = Path(os.environ["FAKE_ZIP"])
if a == ["--version"]:
    print("aws-cli/2.42.7 test fixture")
elif "list-objects-v2" in a:
    entries = [] if os.environ.get("FAKE_EMPTY_PREFIX") else [
        {"Key": "datasets/cholectrack20-archives/new.zip", "LastModified": "2026-12-02T12:00:00Z"},
        {"Key": "datasets/cholectrack20-archives/newer.json", "LastModified": "2026-12-02T13:00:00Z"},
        {"Key": "datasets/cholectrack20-archives/old.zip", "LastModified": "2026-12-01T12:00:00Z"}]
    print(json.dumps({"Contents": entries}))
elif "head-object" in a:
    sha = "0" * 64 if os.environ.get("FAKE_BAD_SHA") else hashlib.sha256(archive.read_bytes()).hexdigest()
    print(json.dumps({"ContentLength": archive.stat().st_size, "ETag": "fixture", "Metadata": {"sha256": sha}}))
elif "cp" in a:
    if os.environ.get("FAKE_DOWNLOAD_FAILURE"):
        sys.exit(7)
    shutil.copyfile(archive, a[a.index("cp") + 2])
else:
    raise SystemExit("Unexpected AWS invocation")
''')

    calls = DownloadTests.calls

    def run_script(self, *args, **env):
        return subprocess.run(["bash", str(self.project / SOURCE.name), "--dest", str(self.dest), *args],
                              env={**self.env, **env}, text=True, capture_output=True)

    def test_latest_archive_dry_run_ignores_non_zip_and_downloads_nothing(self):
        result = self.run_script("--dry-run")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("cholectrack20-archives/new.zip", result.stdout)
        self.assertFalse(any("cp" in a for a in self.calls()))
        self.assertFalse(self.dest.exists())

    def test_explicit_zip_skips_listing_and_keeps_profile_region(self):
        uri = "s3://imran-cse499b/datasets/my archive.zip"
        result = self.run_script("--source", uri, "--profile", "research", "--region", "ap-south-1", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(uri, result.stdout)
        self.assertFalse(any("list-objects-v2" in a for a in self.calls()))
        head = next(a for a in self.calls() if "head-object" in a)
        self.assertEqual(head[:4], ["--profile", "research", "--region", "ap-south-1"])

    def test_download_extract_validate_and_rerun_preserve_existing_files(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        frame = self.dest / "Training/VID01/Frames/000001.png"
        self.assertEqual(frame.read_bytes(), b"synthetic frame")
        self.assertTrue((self.dest / "Training/VID31/VID31.json").is_file())
        self.assertTrue((self.dest / "Testing/VID_TEST/example.txt").is_file())
        self.assertFalse((self.dest / "cholectrack20").exists())
        before = frame.stat().st_mtime_ns
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(frame.stat().st_mtime_ns, before)
        self.assertEqual(sum("cp" in a for a in self.calls()), 1)

    def test_subset_extracts_train_val_but_downloads_single_full_zip(self):
        result = self.run_script("--train-val-only")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.dest / "Testing").exists())
        self.assertTrue((self.dest / "Validation/VID30/Frames/000001.png").is_file())
        upload = next(a for a in self.calls() if "cp" in a)
        self.assertNotIn("--exclude", upload)

    def test_checksum_failure_prevents_extraction(self):
        result = self.run_script(FAKE_BAD_SHA="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256 does not match", result.stdout + result.stderr)
        self.assertFalse(self.dest.exists())

    def test_empty_archive_prefix_does_not_fall_back_to_loose_data(self):
        result = self.run_script(FAKE_EMPTY_PREFIX="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No ZIP archives found", result.stdout + result.stderr)
        self.assertFalse(any("cp" in a or "sync" in a for a in self.calls()))

    def test_path_traversal_is_rejected(self):
        bad = self.root / "bad.zip"
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("cholectrack20/Training/file", "x")
            z.writestr("cholectrack20/Validation/file", "x")
            z.writestr("cholectrack20/../escaped.txt", "bad")
        result = self.run_script(FAKE_ZIP=str(bad))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unsafe ZIP path", result.stdout + result.stderr)
        self.assertFalse((self.root / "escaped.txt").exists())
        self.assertFalse(self.dest.exists())

    def test_symlink_member_is_rejected(self):
        bad = self.root / "link.zip"
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("Training/file", "x")
            z.writestr("Validation/file", "x")
            info = zipfile.ZipInfo("Training/link")
            info.create_system = 3
            info.external_attr = 0o120777 << 16
            z.writestr(info, "../../outside")
        result = self.run_script(FAKE_ZIP=str(bad))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("symlink/special file", result.stdout + result.stderr)
        self.assertFalse(self.dest.exists())

    def test_existing_different_data_is_not_overwritten(self):
        frame = self.dest / "Training/VID01/Frames/000001.png"
        frame.parent.mkdir(parents=True)
        frame.write_bytes(b"existing source data")
        before = frame.stat().st_mtime_ns
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Existing dataset differs", result.stdout + result.stderr)
        self.assertEqual(frame.read_bytes(), b"existing source data")
        self.assertEqual(frame.stat().st_mtime_ns, before)
        self.assertFalse((self.dest / "Validation").exists())


if __name__ == "__main__":
    unittest.main()
