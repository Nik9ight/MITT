"""Run the cloud shell scripts with real file locks and fake installers/AWS; no network or GPU."""
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")

# fcntl implements the same inherited-descriptor locks as Linux flock, including on macOS.
# Stop setup at the first network download, after it has acquired its locks and installed packages.
COMMANDS = r'''
import fcntl, json, os, subprocess, sys, time
from pathlib import Path

name, args = sys.argv[1], sys.argv[2:]
root = Path(os.environ["FIXTURE_ROOT"])
role = os.environ["FIXTURE_ROLE"]

def event(kind):
    with (root / "events.jsonl").open("a") as stream:
        stream.write(json.dumps([role, kind, args]) + "\n")

def hold(stage):
    (root / f"{role}-{stage}-ready").touch()
    if os.environ.get(f"HOLD_{stage.upper()}"):
        deadline = time.monotonic() + 15
        while not (root / f"{role}-{stage}-release").exists():
            if time.monotonic() > deadline:
                raise SystemExit("Fixture timed out waiting for release")
            time.sleep(0.02)

if name == "flock":
    fd = int(args[-1])
    flags = fcntl.LOCK_SH if "-s" in args else fcntl.LOCK_EX
    if "-n" in args:
        flags |= fcntl.LOCK_NB
    if fd == 7:
        (root / f"{role}-apt-wait").touch()
    try:
        fcntl.flock(fd, flags)
    except BlockingIOError:
        sys.exit(1)
elif name == "uname":
    print("Linux" if args == ["-s"] else "x86_64")
elif name in ("nvidia-smi", "df"):
    print("synthetic hardware/filesystem")
elif name == "sudo":
    sys.exit(subprocess.call(args[1:]))
elif name == "apt-get":
    event("apt-start")
    if args == ["update"]:
        hold("apt")
    if os.environ.get("FAIL_APT"):
        sys.exit(19)
    if "install" in args and "python3" in args:
        (root / "bin/python3").symlink_to(sys.executable)
    event("apt-done")
elif name == "curl":
    hold("setup")
    print("Fixture stops before network installation")
    sys.exit(73)
elif name == "aws":
    event("aws")
    if args == ["--version"]:
        print("aws-cli fixture")
    elif "list-objects-v2" in args:
        print(1)
    elif "sync" in args:
        hold("download")
    else:
        raise SystemExit(f"Unexpected AWS invocation: {args}")
else:
    raise SystemExit(f"Unexpected command: {name}")
'''


class CloudLockTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = self.root / "project with spaces"
        self.project.mkdir()
        for name in ("setup_vast.sh", "download_dataset_s3.sh"):
            shutil.copy2(ROOT / name, self.project / name)
        (self.project / "scripts").mkdir()
        (self.project / "scripts/vast_retrain.py").touch()
        (self.project / "requirements.txt").touch()
        self.data = self.root / "dataset with spaces"
        self.data.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        fixture = self.root / "commands.py"
        fixture.write_text(COMMANDS)
        for name in ("flock", "uname", "nvidia-smi", "df", "sudo", "apt-get", "curl", "aws"):
            wrapper = self.bin / name
            wrapper.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} "
                               f"{shlex.quote(str(fixture))} {name} \"$@\"\n")
            wrapper.chmod(0o755)
        # A controlled PATH lets the bootstrap tests simulate missing system Python.
        for name in ("dirname", "mkdir", "date", "tee", "env", "true"):
            (self.bin / name).symlink_to(shutil.which(name))
        (self.bin / "python3").symlink_to(sys.executable)
        self.env = {**os.environ, "PATH": str(self.bin), "FIXTURE_ROOT": str(self.root)}
        self.env.pop("SURGITRACK_DATA", None)
        self.processes = {}

    def start(self, role, script, *args, **env):
        log = (self.root / f"{role}.log").open("w")
        self.addCleanup(log.close)
        process = subprocess.Popen([BASH, str(self.project / script), *args], cwd=self.project,
                                   env={**self.env, "FIXTURE_ROLE": role, **env}, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        self.processes[role] = process

        def stop():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)

        self.addCleanup(stop)

    def setup(self, role="setup", *args, **env):
        self.start(role, "setup_vast.sh", *(args or ("--setup-only",)), **env)

    def download(self, role="download", **env):
        self.start(role, "download_dataset_s3.sh", "--loose", "--train-val-only", "--dry-run",
                   "--dest", str(self.data), **env)

    def output(self, role):
        return (self.root / f"{role}.log").read_text()

    def wait_for(self, role, stage):
        deadline = time.monotonic() + 8
        marker = self.root / f"{role}-{stage}"
        while not marker.exists():
            self.assertIsNone(self.processes[role].poll(), self.output(role))
            self.assertLess(time.monotonic(), deadline, self.output(role))
            time.sleep(0.02)

    def release(self, role, stage):
        (self.root / f"{role}-{stage}-release").touch()

    def finish(self, role, code):
        self.assertEqual(self.processes[role].wait(timeout=8), code, self.output(role))

    def events(self):
        path = self.root / "events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def overlap(self, first):
        for role in (first, "download" if first == "setup" else "setup"):
            if role == "setup":
                self.setup(HOLD_SETUP="1")
            else:
                self.download(HOLD_DOWNLOAD="1")
            self.wait_for(role, f"{role}-ready")
        # Both reached their long-running work, and neither has been released.
        self.assertTrue(all(p.poll() is None for p in self.processes.values()))
        before = self.events()
        self.setup("duplicate-setup")
        self.download("duplicate-download")
        self.setup("training", "--skip-setup", "--data", str(self.data))
        for role in ("duplicate-setup", "duplicate-download", "training"):
            self.finish(role, 1)
        self.assertIn("Another setup", self.output("duplicate-setup"))
        self.assertIn("Another download", self.output("duplicate-download"))
        self.assertEqual(self.events(), before)  # Rejected commands never call apt or AWS.
        self.release("setup", "setup")
        self.release("download", "download")
        self.finish("setup", 73)
        self.finish("download", 0)
        self.download("after-completion")
        self.finish("after-completion", 0)

    def test_setup_then_download_can_overlap(self):
        self.overlap("setup")

    def test_download_then_setup_can_overlap(self):
        self.overlap("download")

    def test_training_blocks_setup_and_download_before_installation(self):
        self.setup("training", "--data", str(self.data), HOLD_SETUP="1")
        self.wait_for("training", "setup-ready")
        before = self.events()
        self.setup()
        self.download()
        self.finish("setup", 1)
        self.finish("download", 1)
        self.assertEqual(self.events(), before)
        self.release("training", "setup")
        self.finish("training", 73)

    def bootstrap(self, first):
        (self.bin / "python3").unlink()
        second = "download" if first == "setup" else "setup"
        getattr(self, first)(HOLD_APT="1")
        self.wait_for(first, "apt-ready")
        getattr(self, second)(HOLD_APT="1")
        self.wait_for(second, "apt-wait")
        self.assertFalse(any(role == second for role, _, _ in self.events()))
        self.release(first, "apt")
        self.wait_for(second, "apt-ready")
        self.release(second, "apt")
        self.finish("setup", 73)
        self.finish("download", 0)
        apt_roles = [role for role, event, _ in self.events() if event.startswith("apt-")]
        self.assertEqual(apt_roles, [first] * 4 + [second] * 4)

    def test_setup_package_installation_serializes_download_bootstrap(self):
        self.bootstrap("setup")

    def test_download_bootstrap_serializes_setup_package_installation(self):
        self.bootstrap("download")

    def test_failed_package_install_releases_locks_and_stops_setup(self):
        self.setup(FAIL_APT="1")
        self.finish("setup", 19)
        self.assertFalse((self.root / "setup-setup-ready").exists())
        self.setup("retry")
        self.finish("retry", 73)
        self.download()
        self.finish("download", 0)

    def test_dataset_cannot_contain_project_or_new_lock_files(self):
        self.start("download", "download_dataset_s3.sh", "--loose", "--dest", str(self.project))
        self.finish("download", 1)
        self.assertIn("must not contain the project", self.output("download"))
        self.assertFalse((self.project / ".vast").exists())
        self.assertEqual(self.events(), [])


if __name__ == "__main__":
    unittest.main()
