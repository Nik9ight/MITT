#!/usr/bin/env bash
# Download and extract the latest dataset ZIP from S3; --loose retains the original sync workflow.
# AWS CLI itself is installed from the official installer if it is unavailable.
# https://docs.aws.amazon.com/cli/latest/reference/s3/sync.html
# https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html
set -Eeuo pipefail

usage() {
    cat <<'USAGE'
Usage: bash download_dataset_s3.sh [options]

  --dest PATH        Local dataset directory (default: /workspace/cholectrack20).
  --source S3_URI    Exact .zip object, or an archive prefix (newest ZIP is selected).
                     Default: s3://imran-cse499b/datasets/cholectrack20-archives/
  --loose            Use the original loose-object sync workflow instead of ZIP extraction.
                     Default source in this mode: s3://imran-cse499b/datasets/cholectrack20/
  --profile NAME     Use an AWS named profile instead of the default credential chain.
  --region REGION    Set the bucket's AWS region, if needed.
  --configure        Run interactive 'aws configure' on THIS machine before downloading.
  --setup-only       Install/check AWS CLI and exit (can combine with --configure).
  --train-val-only   Extract Training/ and Validation/ only (the entire ZIP is still downloaded).
                     In --loose mode, download only those folders.
  --dry-run          Show the selected ZIP or planned sync; do not download or extract data.
  --help             Show this help without installing or accessing S3.

Credentials: existing AWS profile, environment variables or instance role. No keys are embedded here.
Use --configure in the cloud terminal if credentials are not already configured.
Required permissions: s3:ListBucket for archive discovery and s3:GetObject on the chosen archive
(plus kms:Decrypt if the objects use a customer-managed KMS key).

Completed ZIPs are cached in .vast/dataset-archives/. Interrupted downloads restart the object transfer.
ZIP mode reuses identical extracted files and refuses to overwrite different existing files.
ZIP64, CRC and optional SHA-256 upload metadata are checked. Unsafe ZIP paths/symlinks are rejected.
Allow space for both the ZIP and extracted data. Archives are retained after extraction.
In --loose mode, reruns sync new/changed files. Do not run while training uses this dataset.
May run alongside setup_vast.sh --setup-only; system-package installation is serialized.
No uploads, S3 writes, or deletion of local-only files. Training/ and Validation/ go directly under --dest.
Missing AWS CLI is installed locally under .vast/; Ubuntu/Debian root/sudo is needed only
if curl, unzip or python3 is missing. Requires flock (util-linux); no GPU or training environment is required.
USAGE
}

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
SOURCE=''
LOOSE=0
DEST='/workspace/cholectrack20'
PROFILE=''
REGION=''
CONFIGURE=0
SETUP_ONLY=0
TRAIN_VAL_ONLY=0
DRY_RUN=0
while (($#)); do
    case "$1" in
        --dest|--source|--profile|--region)
            (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || fail "$1 needs a value"
            case "$1" in
                --dest) DEST="$2" ;;
                --source) SOURCE="$2" ;;
                --profile) PROFILE="$2" ;;
                --region) REGION="$2" ;;
            esac
            shift 2 ;;
        --configure) CONFIGURE=1; shift ;;
        --setup-only) SETUP_ONLY=1; shift ;;
        --train-val-only) TRAIN_VAL_ONLY=1; shift ;;
        --loose) LOOSE=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) fail "Unknown argument: $1 (use --help)" ;;
    esac
done
if [[ -z "$SOURCE" ]]; then
    if (( LOOSE )); then
        SOURCE='s3://imran-cse499b/datasets/cholectrack20/'
    else
        SOURCE='s3://imran-cse499b/datasets/cholectrack20-archives/'
    fi
fi
[[ "$SOURCE" == s3://*/* ]] || fail 'Use an s3://bucket/prefix/ source.'
if (( LOOSE )) || [[ "$SOURCE" != *.zip ]]; then
    SOURCE="${SOURCE%/}/"
fi
BUCKET_AND_PREFIX="${SOURCE#s3://}"
BUCKET="${BUCKET_AND_PREFIX%%/*}"
PREFIX="${BUCKET_AND_PREFIX#*/}"
[[ -n "$BUCKET" && "$PREFIX" != / && -n "$PREFIX" ]] || fail 'Specify a dataset prefix, not an entire bucket.'
[[ "$DEST" != s3://* ]] || fail '--dest must be a local directory.'

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
TOOLS="$SCRIPT_DIR/.vast"
command -v flock >/dev/null || fail 'flock is required; install util-linux before downloading.'
# Reject an existing source directory containing this checkout before creating lock files.
# The full Python path normalization below also handles new destinations after bootstrap.
if [[ -d "$DEST" ]]; then
    DEST="$(cd -- "$DEST" && pwd -P)"
    [[ "$DEST" != / ]] || fail 'Refusing to use / as the dataset destination.'
    case "$SCRIPT_DIR/" in
        "$DEST/"*) fail 'The dataset destination must not contain the project or download script.' ;;
    esac
fi
mkdir -p "$TOOLS"
# Share the gate with setup-only, but exclude training and concurrent downloads.
exec 9> "$TOOLS/run.lock"
flock -s -n 9 || fail 'Training, evaluation or another exclusive operation is running in this project.'
exec 8> "$TOOLS/download.lock"
flock -n 8 || fail 'Another download is already running in this project.'
NEEDED=()
command -v python3 >/dev/null || NEEDED+=(python3)
if ! command -v aws >/dev/null && [[ ! -x "$TOOLS/bin/aws" ]]; then
    command -v curl >/dev/null || NEEDED+=(curl ca-certificates)
    command -v unzip >/dev/null || NEEDED+=(unzip)
fi
if ((${#NEEDED[@]})); then
    command -v apt-get >/dev/null || fail "Install these system packages first: ${NEEDED[*]}"
    SUDO=()
    if (( EUID != 0 )); then
        command -v sudo >/dev/null || fail "Need root/sudo to install: ${NEEDED[*]}"
        sudo -n true || fail 'Need passwordless sudo for missing system packages.'
        SUDO=(sudo -n)
    fi
    (
        exec 7> "$TOOLS/apt.lock"
        printf 'Waiting for system-package installation lock...\n'
        flock 7
        "${SUDO[@]}" apt-get update
        "${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${NEEDED[@]}"
    )
fi

# Normalize the destination before transfer. Keep scripts/logs outside the source dataset.
DEST="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$DEST")"
[[ "$DEST" != / ]] || fail 'Refusing to use / as the dataset destination.'
case "$SCRIPT_DIR/" in
    "$DEST/"*) fail 'The dataset destination must not contain the project or download script.' ;;
esac
LOG="$TOOLS/download-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$LOG") 2>&1
trap 'printf "Download/setup failed at line %s (exit %s). Log: %s\n" "$LINENO" "$?" "$LOG" >&2' ERR

if [[ -x "$TOOLS/bin/aws" ]]; then
    AWS="$TOOLS/bin/aws"
elif command -v aws >/dev/null; then
    AWS="$(command -v aws)"
else
    [[ "$(uname -s)" == Linux ]] || fail 'Automatic AWS CLI installation is for Linux; install AWS CLI on this OS first.'
    case "$(uname -m)" in
        x86_64) ARCH=x86_64 ;;
        aarch64|arm64) ARCH=aarch64 ;;
        *) fail 'Unsupported architecture for the AWS CLI Linux installer.' ;;
    esac
    INSTALLER="$(mktemp -d "$TOOLS/aws-installer.XXXXXX")"
    # This first ZIP installs the AWS CLI; the dataset ZIP is handled below.
    curl --fail --location --retry 3 "https://awscli.amazonaws.com/awscli-exe-linux-${ARCH}.zip" -o "$INSTALLER/awscliv2.zip"
    unzip -q "$INSTALLER/awscliv2.zip" -d "$INSTALLER"
    "$INSTALLER/aws/install" --install-dir "$TOOLS/aws-cli" --bin-dir "$TOOLS/bin" --update
    AWS="$TOOLS/bin/aws"
fi
"$AWS" --version
export AWS_PAGER=''
export AWS_CLI_AUTO_PROMPT=off
export AWS_RETRY_MODE=standard
export AWS_MAX_ATTEMPTS=10
AWS_CMD=("$AWS")
[[ -z "$PROFILE" ]] || AWS_CMD+=(--profile "$PROFILE")
[[ -z "$REGION" ]] || AWS_CMD+=(--region "$REGION")
if (( CONFIGURE )); then
    [[ -t 0 ]] || fail '--configure requires an interactive terminal. Otherwise configure AWS credentials before running.'
    # Keep credential prompts/answers out of the download log.
    "${AWS_CMD[@]}" configure > /dev/tty 2> /dev/tty
fi
if (( SETUP_ONLY )); then
    printf 'AWS CLI ready. To configure credentials in your cloud terminal:\n  %q configure' "$AWS"
    [[ -z "$PROFILE" ]] || printf ' --profile %q' "$PROFILE"
    printf '\nThen rerun this script with --dest %q\n' "$DEST"
    exit 0
fi

if (( !LOOSE )); then
python3 - "$DEST" "$SOURCE" "$TOOLS" "$TRAIN_VAL_ONLY" "$DRY_RUN" "${AWS_CMD[@]}" <<'PY'
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
import zlib

dest, source, tools = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
train_val_only, dry_run = bool(int(sys.argv[4])), bool(int(sys.argv[5]))
aws = sys.argv[6:]
bucket, key = source[5:].split("/", 1)

def aws_json(*args):
    return json.loads(subprocess.check_output([*aws, *args, "--output", "json"], text=True))

if not key.endswith(".zip"):
    # JSON output is aggregated across all pages by the AWS CLI; do not pick a per-page maximum.
    listing = aws_json("s3api", "list-objects-v2", "--bucket", bucket, "--prefix", key)
    choices = [o for o in listing.get("Contents", []) if o["Key"].endswith(".zip")]
    if not choices:
        raise SystemExit(f"No ZIP archives found under {source}. Upload one first or pass --source s3://bucket/file.zip.")
    key = max(choices, key=lambda o: (o["LastModified"], o["Key"]))["Key"]
uri = f"s3://{bucket}/{key}"
head = aws_json("s3api", "head-object", "--bucket", bucket, "--key", key)
identity = {k: head.get(k) for k in ("ETag", "ContentLength", "LastModified", "VersionId", "Metadata")}
print("Selected ZIP:", uri, flush=True)
print("Extract to:", dest, "(train/val only)" if train_val_only else "(all archived files)", flush=True)
if dry_run:
    raise SystemExit(0)

cache = tools / "dataset-archives"
cache.mkdir(parents=True, exist_ok=True)
archive = cache / (hashlib.sha256(uri.encode()).hexdigest() + ".zip")
record = archive.with_suffix(".json")

def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()

expected_sha = (head.get("Metadata") or {}).get("sha256")
saved = json.loads(record.read_text()) if record.is_file() else {}
reusable = (archive.is_file() and saved.get("source") == uri and saved.get("identity") == identity
            and archive.stat().st_size == head["ContentLength"] and sha256(archive) == saved.get("sha256"))
if not reusable:
    if shutil.disk_usage(cache).free < head["ContentLength"] + 64 * 1024**2:
        raise SystemExit("Insufficient disk space for the compressed ZIP in .vast/dataset-archives/.")
    partial = archive.with_suffix(".zip.partial")
    subprocess.run([*aws, "s3", "cp", uri, str(partial), "--no-progress"], check=True)
    current = aws_json("s3api", "head-object", "--bucket", bucket, "--key", key)
    if {k: current.get(k) for k in identity} != identity:
        raise SystemExit("S3 archive changed during download; rerun using a stable archive.")
    if partial.stat().st_size != head["ContentLength"]:
        raise SystemExit("Downloaded ZIP size does not match S3.")
    actual_sha = sha256(partial)
    if expected_sha and actual_sha.lower() != expected_sha.lower():
        raise SystemExit("ZIP SHA-256 does not match the uploader's S3 metadata; extraction cancelled.")
    with zipfile.ZipFile(partial) as z:
        if z.testzip() is not None:
            raise SystemExit("ZIP CRC check failed; extraction cancelled.")
    partial.replace(archive)
    record.write_text(json.dumps(dict(source=uri, identity=identity, sha256=actual_sha), indent=2))
else:
    print("Reusing verified local ZIP:", archive, flush=True)

def crc32(path):
    value = 0
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            value = zlib.crc32(block, value)
    return value & 0xffffffff

with zipfile.ZipFile(archive) as z:
    infos = z.infolist()
    if not infos:
        raise SystemExit("ZIP is empty.")
    wrapped = all(i.filename == "cholectrack20/" or i.filename.startswith("cholectrack20/") for i in infos)
    plan, seen, required, top_levels = [], set(), 0, set()
    for info in infos:
        name = info.filename
        raw = name.rstrip("/").split("/")
        if name.startswith("/") or "\\" in name or any(p in ("", ".", "..") or ":" in p for p in raw):
            raise SystemExit(f"Unsafe ZIP path: {name}")
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode))):
            raise SystemExit(f"Unsupported ZIP entry (symlink/special file): {name}")
        parts = raw[1:] if wrapped else raw
        if not parts:
            continue
        rel = PurePosixPath(*parts)
        if rel in seen:
            raise SystemExit(f"Duplicate ZIP destination: {rel}")
        seen.add(rel)
        top_levels.add(parts[0])
        if train_val_only and parts[0] not in ("Training", "Validation"):
            continue
        target = dest.joinpath(*parts)
        for parent in [target, *target.parents]:
            if parent == dest:
                break
            if parent.is_symlink():
                raise SystemExit(f"Refusing a symlink extraction destination: {parent}")
            if parent != target and parent.exists() and not parent.is_dir():
                raise SystemExit(f"Existing file blocks extraction: {parent}. Use a fresh --dest.")
        exists = target.exists()
        if exists:
            matches = target.is_dir() if info.is_dir() else (target.is_file() and target.stat().st_size == info.file_size
                                                            and crc32(target) == info.CRC)
            if not matches:
                raise SystemExit(f"Existing dataset differs from ZIP: {target}. Use a fresh --dest; nothing is overwritten.")
        elif not info.is_dir():
            required += info.file_size
        plan.append((info, target, exists))
    if not {"Training", "Validation"}.issubset(top_levels):
        raise SystemExit("ZIP must contain Training/ and Validation/, either flat or inside cholectrack20/.")
    # Reject file/directory collisions before writing any extracted files.
    file_targets = {target for info, target, _ in plan if not info.is_dir()}
    if any(parent in file_targets for _, target, _ in plan for parent in target.parents):
        raise SystemExit("ZIP contains conflicting file/directory paths.")
    dest.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest).free < required + 64 * 1024**2:
        raise SystemExit("Insufficient disk space for the extracted dataset; ZIP is retained.")
    written = 0
    for info, target, exists in plan:
        if exists:
            continue
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".surgitrack-extract-", suffix=".partial", dir=target.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as out, z.open(info) as src:
                shutil.copyfileobj(src, out, length=1024**2)
            # Atomic publication, without replacing an existing dataset file.
            os.link(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        written += 1
    print(f"Extracted {written} new files; identical existing files were preserved.", flush=True)
print("ZIP cache retained:", archive, flush=True)
PY
    (( !DRY_RUN )) || exit 0
else
# Confirm the prefix and access before a large transfer; never require account-wide STS permissions.
for split in Training Validation; do
    if ! COUNT="$("${AWS_CMD[@]}" s3api list-objects-v2 --bucket "$BUCKET" \
        --prefix "${PREFIX}${split}/" --max-keys 1 --no-paginate --query KeyCount --output text)"; then
        printf 'Cannot read %s%s/. Check your credentials, profile, region and S3 permissions.\n' "$SOURCE" "$split" >&2
        printf 'Configure credentials locally with: %q configure\n' "$AWS" >&2
        exit 1
    fi
    [[ "$COUNT" =~ ^[0-9]+$ ]] || fail "Unexpected S3 listing response for ${SOURCE}${split}/: $COUNT"
    (( COUNT > 0 )) || fail "No objects under ${SOURCE}${split}/. Check the dataset folder layout."
done

SYNC_ARGS=(s3 sync "$SOURCE" "$DEST" --no-progress)
if (( TRAIN_VAL_ONLY )); then
    SYNC_ARGS+=(--exclude '*' --include 'Training/*' --include 'Validation/*')
fi
printf 'Source: %s\nDestination: %s\nLog: %s\n' "$SOURCE" "$DEST" "$LOG"
if (( DRY_RUN )); then
    "${AWS_CMD[@]}" "${SYNC_ARGS[@]}" --dryrun
    exit 0
fi
mkdir -p "$DEST"
df -h "$DEST"
"${AWS_CMD[@]}" "${SYNC_ARGS[@]}"

# A second listing catches remaining scheduled transfers. This is a sync comparison, not a full hash audit.
PENDING="$TOOLS/pending-download-$(date -u +%Y%m%dT%H%M%SZ)-$$.txt"
"${AWS_CMD[@]}" "${SYNC_ARGS[@]}" --dryrun > "$PENDING"
[[ ! -s "$PENDING" ]] || fail "Files are still pending (or S3 changed during download). Rerun the same command. See $PENDING"
fi

python3 - "$DEST" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
override = root / "Training/VID31/VID31.json"
if not override.is_file():
    raise SystemExit(f"Missing corrected VID30 annotations: {override}")
for split, expected_videos, expected_frames in (("Training", 9, 14231), ("Validation", 2, 4430)):
    dirs = sorted(p for p in (root / split).glob("VID*") if p.is_dir() and p.name != "VID31")
    if len(dirs) != expected_videos:
        raise SystemExit(f"{split}: expected {expected_videos} usable videos, found {len(dirs)}")
    count = 0
    for vd in dirs:
        label = override if vd.name == "VID30" else vd / f"{vd.name}.json"
        annotations = json.loads(label.read_text())["annotations"]
        count += len(annotations)
        for frame in annotations:
            png = vd / "Frames" / f"{int(frame):06d}.png"
            if not png.is_file() or png.stat().st_size == 0:
                raise SystemExit(f"Missing or empty frame: {png}")
    if count != expected_frames:
        raise SystemExit(f"{split}: expected {expected_frames} annotated frames, found {count}")
    print(f"Verified {split}: {len(dirs)} videos, {count} annotated frames")
print("Dataset ready for retraining:", root)
PY
printf 'Download complete. Start training from the project directory with:\n  bash setup_vast.sh --data %q\n' "$DEST"
