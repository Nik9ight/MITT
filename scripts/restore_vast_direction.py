"""Download DIR14 weights, inference config and completion record from an S3 result backup."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.parse import urlsplit

import paths

FILES = ("best.pt", "config.json", "done.json")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def direction_inputs(folder=None):
    """Read-only fingerprint used before training, on resume and after inference."""
    folder = folder or paths.DIR / paths.VAST_REUSED_DIRECTION
    for name in FILES:
        if not (folder / name).is_file() or (folder / name).stat().st_size == 0:
            raise FileNotFoundError(f"Missing DIR14 artifact: {folder / name}. Run scripts/restore_vast_direction.py first.")
    config = json.loads((folder / "config.json").read_text())
    done = json.loads((folder / "done.json").read_text())
    expected = dict(name=paths.VAST_REUSED_DIRECTION, batch=32, pad=0.5, resize="letterbox",
                    attn="global", geom=False, balance="within_class")
    if any(config.get(k) != v for k, v in expected.items()) or done.get("name") != paths.VAST_REUSED_DIRECTION:
        raise ValueError("Direction records do not describe the completed DIR14 recipe")
    hashes = {name: digest(folder / name) for name in FILES}
    source = None
    receipt = folder / "restore.json"
    if receipt.is_file():
        restored = json.loads(receipt.read_text())
        if (restored.get("direction") != paths.VAST_REUSED_DIRECTION
                or {name: restored.get("files", {}).get(name, {}).get("sha256") for name in FILES} != hashes):
            raise RuntimeError("DIR14 files differ from the recorded S3 download")
        source = restored["source"]
    return dict(direction=paths.VAST_REUSED_DIRECTION, sha256=hashes, source=source)


def select_backup(objects):
    """Select by backup time, never by a held-out score; reject incomplete newest backups."""
    suffix = f"/{paths.VAST_REUSED_DIRECTION}/best.pt"
    candidates = [obj for obj in objects if obj["Key"].endswith(suffix)]
    if not candidates:
        raise FileNotFoundError("No DIR14 best.pt found under the S3 prefix. Pass --source with the actual backup prefix.")
    best = max(candidates, key=lambda obj: (obj["LastModified"], obj["Key"]))
    prefix = best["Key"][:-len("best.pt")]
    by_key = {obj["Key"]: obj for obj in objects}
    if any(prefix + name not in by_key or by_key[prefix + name]["Size"] <= 0 for name in FILES):
        raise FileNotFoundError(f"Newest DIR14 backup is incomplete: {prefix}; need {', '.join(FILES)}")
    return {name: by_key[prefix + name] for name in FILES}


def restore(aws, source):
    uri = urlsplit(source)
    if uri.scheme != "s3" or not uri.netloc or uri.query or uri.fragment:
        raise ValueError("--source must be an s3://bucket/backup-prefix/ URI")
    prefix = uri.path.strip("/")
    if prefix:
        prefix += "/"
    folder = paths.DIR / paths.VAST_REUSED_DIRECTION
    if folder.exists():
        recorded = direction_inputs(folder)
        if recorded["source"] and not recorded["source"].startswith(source.rstrip("/") + "/"):
            raise FileExistsError("Existing DIR14 came from another S3 prefix; refusing to replace it")
        print(f"DIR14 already present and checked: {folder}")
        return recorded

    def call(*args):
        env = {**os.environ, "AWS_PAGER": "", "AWS_CLI_AUTO_PROMPT": "off"}
        return json.loads(subprocess.check_output([*aws, "--output", "json", *map(str, args)], env=env, text=True))

    listing = call("s3api", "list-objects-v2", "--bucket", uri.netloc, "--prefix", prefix)
    selected = select_backup(listing.get("Contents", []))
    source_folder = f"s3://{uri.netloc}/{selected['best.pt']['Key'][:-len('best.pt')]}"
    print(f"Selected DIR14 backup: {source_folder}", flush=True)
    paths.DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".restore-dir14-", dir=paths.DIR) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir()
        files = {}
        for name, obj in selected.items():
            print(f"Downloading {name} ({obj['Size']} bytes)", flush=True)
            meta = call("s3api", "get-object", "--bucket", uri.netloc, "--key", obj["Key"],
                        "--if-match", obj["ETag"], stage / name)
            if (stage / name).stat().st_size != obj["Size"] or meta.get("ETag") != obj["ETag"]:
                raise RuntimeError(f"Downloaded object changed or is incomplete: {name}")
            files[name] = dict(uri=f"s3://{uri.netloc}/{obj['Key']}", etag=obj["ETag"], size=obj["Size"],
                               version_id=meta.get("VersionId"), sha256=digest(stage / name))
        (stage / "restore.json").write_text(json.dumps(dict(direction=paths.VAST_REUSED_DIRECTION,
                                                           source=source_folder, files=files), indent=2) + "\n")
        result = direction_inputs(stage)
        stage.rename(folder)
    print(f"Restored DIR14: {folder}\nWeights SHA-256: {result['sha256']['best.pt']}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=paths.VAST_DIRECTION_S3_PREFIX, help="S3 backup prefix; newest DIR14 copy is selected")
    ap.add_argument("--profile", help="AWS CLI profile on this machine")
    ap.add_argument("--region", help="AWS region")
    a = ap.parse_args()
    local_aws = paths.VAST_SETUP / "bin/aws"
    executable = str(local_aws) if local_aws.is_file() else shutil.which("aws")
    if not executable:
        ap.error("Install/configure AWS CLI first: bash download_dataset_s3.sh --setup-only --configure")
    aws = [executable]
    if a.profile:
        aws += ["--profile", a.profile]
    if a.region:
        aws += ["--region", a.region]
    # Share the cloud setup/training/download lock. Import here so helpers remain portable.
    import fcntl
    paths.VAST_SETUP.mkdir(parents=True, exist_ok=True)
    with (paths.VAST_SETUP / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error("Setup, training or another download is running in this project")
        restore(aws, a.source)


if __name__ == "__main__":
    main()
