#!/usr/bin/env bash
# One-off utility: download loose S3 objects, create a dataset ZIP, then upload it to the same bucket.
# Keep download_dataset_s3.sh beside this file; it installs/checks download dependencies and validates the data.
# Source files are read-only during archiving. ZIPs live outside the loose-object S3 prefix.
set -Eeuo pipefail

usage() {
    cat <<'USAGE'
Usage: bash temp_zip_upload_dataset.sh [options]

  --data PATH        Local download directory (default: /workspace/cholectrack20; created as needed).
  --source URI       Loose dataset source (default: s3://imran-cse499b/datasets/cholectrack20/).
  --output PATH      Local ZIP path (default: a unique ZIP beside the dataset).
  --s3-prefix URI    Upload folder (default: s3://imran-cse499b/datasets/cholectrack20-archives/).
  --profile NAME     AWS named profile; otherwise use the usual AWS credential chain.
  --region REGION    AWS bucket region, if needed.
  --configure        Configure AWS credentials interactively before downloading.
  --help             Show help without creating files or accessing AWS.

First calls download_dataset_s3.sh --loose to sync the full dataset and validate train/val files.
Only after a successful download does it create a ZIP64 archive and upload the ZIP.
Creates a cholectrack20/ top-level folder, including Testing/ if present in the downloaded data.
Allow local space for both the downloaded dataset and its ZIP (roughly twice the dataset size).
Keeps the source dataset and the local ZIP. Never overwrites an existing local archive.
Uploads under a unique S3 name, then checks the remote size and SHA-256 metadata.
Credentials need s3:ListBucket and s3:GetObject for the source, plus s3:ListBucket,
s3:PutObject and s3:GetObject for the archive destination
(and appropriate KMS permissions if required by the bucket). No credentials are embedded here.
The companion downloader must be in the same directory. Repeated runs skip matching downloaded files.
USAGE
}

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
DATA_DIR='/workspace/cholectrack20'
SOURCE='s3://imran-cse499b/datasets/cholectrack20/'
OUTPUT=''
S3_PREFIX='s3://imran-cse499b/datasets/cholectrack20-archives/'
PROFILE=''
REGION=''
CONFIGURE=0
while (($#)); do
    case "$1" in
        --data|--source|--output|--s3-prefix|--profile|--region)
            (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || fail "$1 needs a value"
            case "$1" in
                --data) DATA_DIR="$2" ;;
                --source) SOURCE="$2" ;;
                --output) OUTPUT="$2" ;;
                --s3-prefix) S3_PREFIX="$2" ;;
                --profile) PROFILE="$2" ;;
                --region) REGION="$2" ;;
            esac
            shift 2 ;;
        --configure) CONFIGURE=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) fail "Unknown argument: $1" ;;
    esac
done
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
[[ -f "$SCRIPT_DIR/download_dataset_s3.sh" ]] || fail 'Keep download_dataset_s3.sh beside this script.'
[[ "$SOURCE" == s3://*/* && "$SOURCE" != *.zip ]] || fail '--source must be the loose-object S3 dataset prefix.'
SOURCE="${SOURCE%/}/"
[[ "$S3_PREFIX" == s3://*/* ]] || fail '--s3-prefix must be s3://bucket/folder/'
S3_PREFIX="${S3_PREFIX%/}/"
BUCKET_AND_PREFIX="${S3_PREFIX#s3://}"
BUCKET="${BUCKET_AND_PREFIX%%/*}"
PREFIX="${BUCKET_AND_PREFIX#*/}"
[[ -n "$BUCKET" && -n "$PREFIX" && "$PREFIX" != / ]] || fail 'Specify a bucket and archive folder.'
case "$S3_PREFIX" in
    "$SOURCE"*) fail 'Choose an archive prefix outside the loose dataset prefix to avoid downloading ZIPs into the dataset.' ;;
esac
if [[ -n "$OUTPUT" ]]; then
    [[ "$OUTPUT" == *.zip ]] || fail '--output must end in .zip'
    [[ ! -e "$OUTPUT" && ! -e "$OUTPUT.partial" ]] || fail "Output already exists: $OUTPUT (or its .partial file)"
fi

DOWNLOAD_CMD=(bash "$SCRIPT_DIR/download_dataset_s3.sh" --loose --source "$SOURCE" --dest "$DATA_DIR")
[[ -z "$PROFILE" ]] || DOWNLOAD_CMD+=(--profile "$PROFILE")
[[ -z "$REGION" ]] || DOWNLOAD_CMD+=(--region "$REGION")
(( !CONFIGURE )) || DOWNLOAD_CMD+=(--configure)
printf '[1/3] Downloading and validating dataset from %s\n' "$SOURCE"
# The downloader owns the shared lock during acquisition. Acquire it here only after the child exits,
# avoiding a nested lock failure. If another job still holds it after a short wait, stop before archiving.
"${DOWNLOAD_CMD[@]}"

command -v python3 >/dev/null || fail 'Download setup did not provide python3.'
command -v flock >/dev/null || fail 'Download setup did not provide flock.'
DATA_DIR="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve(strict=True))' "$DATA_DIR")"
[[ -d "$DATA_DIR/Training" && -d "$DATA_DIR/Validation" ]] || fail 'Downloaded dataset must contain Training/ and Validation/.'
case "$SCRIPT_DIR/" in
    "$DATA_DIR/"*) fail 'Keep this script outside the source dataset.' ;;
esac
TOKEN="$(python3 -c 'from datetime import datetime, timezone; import uuid; print(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12])')"
ARCHIVE_NAME="cholectrack20-${TOKEN}.zip"
[[ -n "$OUTPUT" ]] || OUTPUT="$(dirname -- "$DATA_DIR")/$ARCHIVE_NAME"
OUTPUT="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$OUTPUT")"
case "$OUTPUT" in
    "$DATA_DIR"|"$DATA_DIR/"*) fail 'Create the ZIP outside the dataset directory.' ;;
esac
[[ "$OUTPUT" == *.zip ]] || fail '--output must end in .zip'
[[ ! -e "$OUTPUT" && ! -e "$OUTPUT.partial" ]] || fail "Output already exists: $OUTPUT (or its .partial file)"
KEY="${PREFIX}${ARCHIVE_NAME}"
S3_URI="s3://${BUCKET}/${KEY}"

if [[ -x "$SCRIPT_DIR/.vast/bin/aws" ]]; then
    AWS="$SCRIPT_DIR/.vast/bin/aws"
elif command -v aws >/dev/null; then
    AWS="$(command -v aws)"
else
    fail 'AWS CLI is missing. Run: bash download_dataset_s3.sh --setup-only'
fi
AWS_CMD=("$AWS")
[[ -z "$PROFILE" ]] || AWS_CMD+=(--profile "$PROFILE")
[[ -z "$REGION" ]] || AWS_CMD+=(--region "$REGION")
export AWS_PAGER=''
export AWS_CLI_AUTO_PROMPT=off
export AWS_RETRY_MODE=standard
export AWS_MAX_ATTEMPTS=10
mkdir -p "$SCRIPT_DIR/.vast"
exec 9> "$SCRIPT_DIR/.vast/run.lock"
# The downloader's background log `tee` inherits its lock descriptor and can outlive it briefly,
# so wait a short time for that release instead of failing immediately.
flock -w 60 9 || fail 'Another download, setup or training process is running in this project.'
trap 'printf "Stopped at line %s (exit %s). Source data and any archive files were retained.\n" "$LINENO" "$?" >&2' ERR

# Fail on authentication/list errors rather than treating them as proof that the destination is unused.
COUNT="$("${AWS_CMD[@]}" s3api list-objects-v2 --bucket "$BUCKET" --prefix "$KEY" \
    --max-keys 1 --no-paginate --query KeyCount --output text)"
[[ "$COUNT" == 0 ]] || fail "Archive key already exists or could not be checked: $S3_URI"
printf 'Dataset: %s\nLocal ZIP: %s\nS3 destination: %s\n' "$DATA_DIR" "$OUTPUT" "$S3_URI"
printf '[2/3] Creating and verifying the dataset ZIP\n'

python3 - "$DATA_DIR" "$OUTPUT" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

root, archive = map(Path, sys.argv[1:])
partial = Path(str(archive) + ".partial")
archive.parent.mkdir(parents=True, exist_ok=True)

def snapshot():
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"Symlink in source dataset; refusing to include its target: {path}")
        if path.is_file():
            st = path.stat()
            result[path.relative_to(root).as_posix()] = [st.st_size, st.st_mtime_ns]
        elif not path.is_dir():
            raise RuntimeError(f"Unsupported dataset entry: {path}")
    return result

before = snapshot()
if not before:
    raise SystemExit("Dataset has no files.")
size = sum(st[0] for st in before.values())
required = int(size * 1.02) + 64 * 1024**2
free = shutil.disk_usage(archive.parent).free
if free < required:
    raise SystemExit(f"Insufficient disk: need about {required / 2**30:.2f} GiB free, have {free / 2**30:.2f} GiB")
Path(str(archive) + ".before.json").write_text(json.dumps(before, indent=1))
print(f"Archiving {len(before)} files ({size / 2**30:.2f} GiB); ZIP64 enabled", flush=True)
try:
    with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1,
                         allowZip64=True, strict_timestamps=False) as z:
        # Retain empty directories as well as files, without absolute paths in the archive.
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise RuntimeError(f"Source changed to a symlink: {path}")
            z.write(path, str(Path("cholectrack20") / path.relative_to(root)))
    with zipfile.ZipFile(partial) as z:
        bad = z.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC verification failed: {bad}")
finally:
    after = snapshot()
    Path(str(archive) + ".after.json").write_text(json.dumps(after, indent=1))
    if before != after:
        raise RuntimeError("DATASET CHANGED during archiving; upload cancelled.")
    print("DATASET UNCHANGED", flush=True)

# Publish the completed archive without replacing an existing file (same filesystem).
os.link(partial, archive)
partial.unlink()
sha = hashlib.sha256()
with archive.open("rb") as f:
    for block in iter(lambda: f.read(8 * 1024**2), b""):
        sha.update(block)
Path(str(archive) + ".sha256").write_text(sha.hexdigest() + "\n")
print("ZIP integrity check passed. SHA-256:", sha.hexdigest(), flush=True)
PY

SHA256="$(cat "$OUTPUT.sha256")"
printf '[3/3] Uploading the verified ZIP to %s\n' "$S3_URI"
"${AWS_CMD[@]}" s3 cp "$OUTPUT" "$S3_URI" --content-type application/zip \
    --metadata "sha256=$SHA256" --no-progress
"${AWS_CMD[@]}" s3api head-object --bucket "$BUCKET" --key "$KEY" --output json > "$OUTPUT.s3.json"
python3 - "$OUTPUT" "$SHA256" <<'PY'
import json
from pathlib import Path
import sys
archive = Path(sys.argv[1])
head = json.loads(Path(str(archive) + ".s3.json").read_text())
if head["ContentLength"] != archive.stat().st_size:
    raise SystemExit("Uploaded object size does not match the local ZIP.")
if head.get("Metadata", {}).get("sha256") != sys.argv[2]:
    raise SystemExit("Uploaded object is missing the expected SHA-256 metadata.")
print("Upload verified: matching size and SHA-256 metadata.")
PY
printf 'Uploaded: %s\nLocal ZIP retained: %s\n' "$S3_URI" "$OUTPUT"
