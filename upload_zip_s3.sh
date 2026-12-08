#!/usr/bin/env bash
# Upload an existing ZIP using the AWS CLI; keep the local archive unchanged.
# https://docs.aws.amazon.com/cli/latest/reference/s3/cp.html
set -Eeuo pipefail

usage() {
    cat <<'USAGE'
Usage: bash upload_zip_s3.sh --zip PATH [options]

  --zip PATH        Existing local .zip file to upload (required).
  --dest S3_URI     Bucket, folder ending in /, or exact .zip object name.
                    Default: s3://imran-cse499b/datasets/cholectrack20-archives/
  --profile NAME    AWS named profile (otherwise use existing credentials).
  --region REGION   Bucket's AWS region, if needed.
  --dry-run         Print the upload command without contacting AWS.
  --help, -h        Show this help.

Examples:
  bash upload_zip_s3.sh --zip /workspace/cholectrack20.zip
  bash upload_zip_s3.sh --zip "./my dataset.zip" --dest s3://my-bucket/uploads/
  bash upload_zip_s3.sh --zip ./dataset.zip --dest s3://my-bucket/archive.zip --profile research

Requires AWS CLI and credentials configured through 'aws configure', an AWS
profile, environment variables, or an instance role. No keys are stored here.
The local ZIP is retained. An existing object at the same S3 key is replaced.
USAGE
}

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

ZIP_PATH=''
DEST='s3://imran-cse499b/datasets/cholectrack20-archives/'
PROFILE=''
REGION=''
DRY_RUN=0
while (($#)); do
    case "$1" in
        --zip|--dest|--profile|--region)
            (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || fail "$1 needs a value"
            case "$1" in
                --zip) ZIP_PATH="$2" ;;
                --dest) DEST="$2" ;;
                --profile) PROFILE="$2" ;;
                --region) REGION="$2" ;;
            esac
            shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) fail "Unknown argument: $1 (use --help)" ;;
    esac
done

[[ -n "$ZIP_PATH" ]] || fail 'Provide --zip /path/to/archive.zip'
[[ -f "$ZIP_PATH" && -r "$ZIP_PATH" ]] || fail "ZIP is not a readable file: $ZIP_PATH"
[[ "$ZIP_PATH" == *.[zZ][iI][pP] ]] || fail '--zip must point to a .zip file.'
# An absolute path also protects filenames that start with a dash.
ZIP_PATH="$(cd -- "$(dirname -- "$ZIP_PATH")" && pwd -P)/$(basename -- "$ZIP_PATH")"

[[ "$DEST" == s3://* ]] || fail '--dest must start with s3://'
BUCKET_AND_KEY="${DEST#s3://}"
BUCKET="${BUCKET_AND_KEY%%/*}"
[[ -n "$BUCKET" && "$BUCKET" != *[[:space:]]* ]] || fail 'Specify a bucket in --dest.'
if [[ "$BUCKET_AND_KEY" != */* ]]; then
    DEST="$DEST/"
fi
if [[ "$DEST" == */ ]]; then
    DEST="$DEST$(basename -- "$ZIP_PATH")"
fi
[[ "$DEST" == *.[zZ][iI][pP] ]] || fail 'Use a destination folder ending in / or an exact .zip object name.'

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
AWS='aws'
if command -v aws >/dev/null; then
    AWS="$(command -v aws)"
elif [[ -x "$SCRIPT_DIR/.vast/bin/aws" ]]; then
    AWS="$SCRIPT_DIR/.vast/bin/aws"
elif (( !DRY_RUN )); then
    fail 'Install AWS CLI first: https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html'
fi
AWS_CMD=("$AWS")
[[ -z "$PROFILE" ]] || AWS_CMD+=(--profile "$PROFILE")
[[ -z "$REGION" ]] || AWS_CMD+=(--region "$REGION")
UPLOAD_CMD=("${AWS_CMD[@]}" s3 cp "$ZIP_PATH" "$DEST" --content-type application/zip)

printf 'Local ZIP: %s\nDestination: %s\n' "$ZIP_PATH" "$DEST"
if (( DRY_RUN )); then
    printf 'Dry run:'
    printf ' %q' "${UPLOAD_CMD[@]}"
    printf '\n'
    exit 0
fi

export AWS_PAGER=''
export AWS_CLI_AUTO_PROMPT=off
if "${UPLOAD_CMD[@]}"; then
    printf 'Uploaded successfully: %s\n' "$DEST"
else
    STATUS=$?
    printf 'Upload failed (exit %s). Local ZIP retained: %s\n' "$STATUS" "$ZIP_PATH" >&2
    exit "$STATUS"
fi
