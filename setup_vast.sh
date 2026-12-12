#!/usr/bin/env bash
# Vast.ai Ubuntu/Debian NVIDIA container: registered training recipes + TRK22 validation.
# Fresh detector training, optionally reusing the completed DIR14 direction model.
# Dependencies: requirements.txt is the authoritative package lock; do not replace unavailable pins silently.
# References: https://docs.vast.ai/guides/instances/docker-environment
#             https://docs.astral.sh/uv/guides/install-python/
#             https://github.com/JonathonLuiten/TrackEval
set -Eeuo pipefail

usage() {
    cat <<'USAGE'
Usage: bash setup_vast.sh --data /workspace/cholectrack20 [--det-imgsz 640|832] [--det-batch 16|32] [--reuse-dir14] [--resume] [--skip-setup]
       bash setup_vast.sh --setup-only

  --data PATH     Dataset root containing Training/ and Validation/.
                  Keep Training/VID31/VID31.json: it supplies the corrected VID30 labels.
  --setup-only    Install system packages, Python 3.11.15, pinned requirements,
                  TrackEval and generic pretrained weights; do not train.
                  May run alongside download_dataset_s3.sh in another terminal.
  --skip-setup    Use the previously installed project .venv311 environment.
  --det-batch N   Detector batch: 16 (default) or 32. Direction training always uses 32.
                  Batch 32 starts a separate experiment from generic pretrained weights.
  --det-imgsz N   Detector input size: 640 (default) or 832. Size 832 requires batch 16.
  --reuse-dir14   Skip direction training and reuse downloaded DIR14 (requires detector batch 16).
                  Download first with: python3 scripts/restore_vast_direction.py
  --resume        Continue this same cloud run from saved checkpoints; completed stages are skipped.
                  Keep --det-imgsz, --det-batch and --reuse-dir14 as when starting this run.
  --help          Print this help without installing anything.

Requires Linux x86_64, flock (util-linux), an exposed NVIDIA GPU, internet access and root/passwordless sudo
for apt packages during setup. The host supplies the NVIDIA driver; this script does not install it.
The original batch-16 detector recipe ran on 12 GB VRAM. Batch 32 needs more memory.
Both models train sequentially unless --reuse-dir14 is supplied.
Use tmux for a long run, e.g. tmux new -s surgitrack, then run the command above.
Default outputs: DET17 / DIR13 / CACHE37 / TRK29 (configured in scripts/paths.py).
With --det-batch 32: DET18 / DIR14 / CACHE38 / TRK30. Earlier outputs are preserved.
With --det-imgsz 832 --det-batch 16: DET20 / DIR15 / CACHE42 / TRK32.
The 832-px preset works on a fresh instance without previous experiment checkpoints or records.
With --reuse-dir14 --det-batch 16: 640 px uses DET21 / CACHE43 / TRK33;
832 px uses DET22 / CACHE44 / TRK34. Both share DIR14 and preserve fresh-run outputs.
No test-set scoring. Dataset remains read-only. OOM stops the run without reducing batch size.
USAGE
}

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
SETUP_ONLY=0
SKIP_SETUP=0
RESUME=0
REUSE_DIR14=0
DET_BATCH=16
DET_IMGSZ=640
DATA_DIR="${SURGITRACK_DATA:-}"
while (($#)); do
    case "$1" in
        --data) (($# >= 2)) || fail '--data needs a path'; DATA_DIR="$2"; shift 2 ;;
        --det-batch)
            (($# >= 2)) || fail '--det-batch needs 16 or 32'
            case "$2" in 16|32) DET_BATCH="$2" ;; *) fail '--det-batch must be 16 or 32' ;; esac
            shift 2 ;;
        --det-imgsz)
            (($# >= 2)) || fail '--det-imgsz needs 640 or 832'
            case "$2" in 640|832) DET_IMGSZ="$2" ;; *) fail '--det-imgsz must be 640 or 832' ;; esac
            shift 2 ;;
        --setup-only) SETUP_ONLY=1; shift ;;
        --skip-setup) SKIP_SETUP=1; shift ;;
        --resume) RESUME=1; shift ;;
        --reuse-dir14) REUSE_DIR14=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) fail "Unknown argument: $1 (use --help)" ;;
    esac
done
(( DET_IMGSZ != 832 || DET_BATCH == 16 )) || fail 'The registered 832-px experiment requires --det-batch 16'
(( !REUSE_DIR14 || DET_BATCH == 16 )) || fail '--reuse-dir14 requires --det-batch 16'
(( !SETUP_ONLY || (!SKIP_SETUP && !RESUME) )) || fail '--setup-only cannot be combined with --skip-setup or --resume'
(( SETUP_ONLY )) || [[ -n "$DATA_DIR" ]] || fail 'Supply --data /path/to/cholectrack20'
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail 'Run this on the Linux x86_64 cloud instance.'

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$PROJECT_DIR"
export SURGITRACK_WORK="$PROJECT_DIR"
if [[ -n "$DATA_DIR" ]]; then
    [[ -d "$DATA_DIR" ]] || fail "Dataset directory does not exist: $DATA_DIR"
    SURGITRACK_DATA="$(cd -- "$DATA_DIR" && pwd -P)"
    export SURGITRACK_DATA
    case "$PROJECT_DIR/" in
        "$SURGITRACK_DATA/"*) fail 'The project/output directory must not be inside the source dataset.' ;;
    esac
fi
[[ -f requirements.txt && -f scripts/vast_retrain.py ]] || fail 'Upload the project, not just this shell file.'
command -v nvidia-smi >/dev/null || fail 'No nvidia-smi. Use a Vast NVIDIA GPU instance.'
nvidia-smi -L

mkdir -p .vast
LOG_FILE="$PROJECT_DIR/.vast/run-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
exec > >(tee -a "$LOG_FILE") 2>&1
trap 'printf "FAILED at line %s (exit %s). Log: %s\n" "$LINENO" "$?" "$LOG_FILE" >&2' ERR
printf 'Project: %s\nLog: %s\n' "$PROJECT_DIR" "$LOG_FILE"
df -h "$PROJECT_DIR" /dev/shm

# Setup-only and downloads share the gate; training/evaluation require exclusive access.
# Keep a separate setup lock so two installers cannot change the environment together.
command -v flock >/dev/null || fail 'flock is required; install util-linux before running setup.'
exec 9> .vast/run.lock
if (( SETUP_ONLY )); then
    flock -s -n 9 || fail 'Training, evaluation or another exclusive operation is running in this project.'
else
    flock -n 9 || fail 'Setup, training or a download is running in this project.'
fi
exec 8> .vast/setup.lock
flock -n 8 || fail 'Another setup process is running in this project.'

if (( !SKIP_SETUP )); then
    command -v apt-get >/dev/null || fail 'Setup supports Ubuntu/Debian (apt-get).'
    SUDO=()
    if (( EUID != 0 )); then
        command -v sudo >/dev/null || fail 'Need root or passwordless sudo to install system packages.'
        sudo -n true || fail 'Need passwordless sudo for system packages.'
        SUDO=(sudo -n)
    fi
    (
        # Serialize only system-package installation with the downloader's bootstrap.
        exec 7> .vast/apt.lock
        printf 'Waiting for system-package installation lock...\n'
        flock 7
        "${SUDO[@]}" apt-get update
        "${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
            ca-certificates curl git build-essential pkg-config ffmpeg libgl1 libglib2.0-0 \
            libgomp1 libsm6 libxext6 tmux rsync unzip util-linux
    )
fi

export UV_CACHE_DIR="$PROJECT_DIR/.vast/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.vast/python"
export TORCH_HOME="$PROJECT_DIR/.vast/torch"
export YOLO_CONFIG_DIR="$PROJECT_DIR/.vast/ultralytics"
export PYTHONUNBUFFERED=1
PYTHON="$PROJECT_DIR/.venv311/bin/python"

if (( !SKIP_SETUP )); then
    # Pin the bootstrap tool; installing Python does not replace the system Python.
    curl --fail --location --retry 3 https://astral.sh/uv/0.13.12/install.sh -o .vast/install-uv.sh
    UV_UNMANAGED_INSTALL="$PROJECT_DIR/.vast/bin" sh .vast/install-uv.sh
    UV="$PROJECT_DIR/.vast/bin/uv"
    if [[ ! -x "$PYTHON" ]]; then
        "$UV" python install 3.11.15
        "$UV" venv --python 3.11.15 --seed "$PROJECT_DIR/.venv311"
    fi
    "$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'
    "$PYTHON" -m pip install --upgrade pip setuptools wheel

    # cython_bbox needs NumPy/Cython available when compiling; install the locked versions first.
    mapfile -t BUILD_DEPS < <(awk '/^(numpy|Cython|cython_bbox)==/ {print}' requirements.txt)
    ((${#BUILD_DEPS[@]} == 3)) || fail 'Missing NumPy/Cython/cython_bbox pins in requirements.txt.'
    for requirement in "${BUILD_DEPS[@]}"; do
        if [[ "$requirement" != cython_bbox==* ]]; then
            "$PYTHON" -m pip install "$requirement"
        fi
    done
    for requirement in "${BUILD_DEPS[@]}"; do
        if [[ "$requirement" == cython_bbox==* ]]; then
            "$PYTHON" -m pip install --no-build-isolation --no-deps "$requirement"
        fi
    done
    if ! "$PYTHON" -m pip install -r requirements.txt \
        pycocotools==2.0.10 scikit-image==0.25.2 tabulate==0.9.0; then
        fail 'Pinned dependency installation failed. See pip output; no versions were silently substituted.'
    fi

    # Preserve a supplied original TrackEval checkout. Otherwise fetch upstream and record its revision.
    mkdir -p external
    if [[ ! -d external/TrackEval ]]; then
        git clone --depth 1 https://github.com/JonathonLuiten/TrackEval.git external/TrackEval
    fi
    [[ -f external/TrackEval/trackeval/__init__.py ]] || fail 'external/TrackEval is incomplete.'
    "$PYTHON" - <<'PY'
from pathlib import Path
import re
# The original workspace also used this compatibility patch. Do not install TrackEval's old NumPy lock.
for path in Path("external/TrackEval/trackeval").rglob("*.py"):
    original = path.read_text()
    patched = re.sub(r"\bnp\.(float|int|bool|complex|object|str)\b", r"\1", original)
    if patched != original:
        path.write_text(patched)
        print("NumPy compatibility:", path)
PY
    if git -C external/TrackEval rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        git -C external/TrackEval rev-parse HEAD > .vast/trackeval-revision.txt
    else
        printf 'Supplied source copy; Python source hashes are recorded in the run manifest.\n' > .vast/trackeval-revision.txt
    fi
fi

[[ -x "$PYTHON" ]] || fail 'No .venv311 environment. Run without --skip-setup first.'
"$PYTHON" -m pip check
"$PYTHON" - <<'PY'
import sys
assert sys.version_info[:2] == (3, 11), sys.version
sys.path.insert(0, "scripts")
import cv2, numpy, scipy, torch, torchvision, ultralytics
import run_eval
assert torch.cuda.is_available(), "CUDA unavailable: check the Vast host driver and GPU passthrough."
assert torch.version.cuda == "12.8", f"Expected CUDA 12.8 build, got {torch.version.cuda}"
x = torch.randn(32, 32, device="cuda")
assert torch.isfinite(x @ x).all().item()
boxes = torch.tensor([[0., 0., 5., 5.], [1., 1., 4., 4.]], device="cuda")
torchvision.ops.nms(boxes, torch.tensor([0.9, 0.8], device="cuda"), 0.3)
torch.cuda.synchronize()
print("Python", sys.version.split()[0], "Torch", torch.__version__, "CUDA", torch.version.cuda)
print("GPU", torch.cuda.get_device_name(0), "VRAM GiB", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
PY
"$PYTHON" -m pip freeze > .vast/environment.txt
"$PYTHON" -B scripts/test_hbgm_fixes.py
"$PYTHON" -B scripts/test_vast_retrain.py
"$PYTHON" -B scripts/test_restore_vast_direction.py

if (( !SKIP_SETUP )); then
    mkdir -p external/pretrained
    (
        cd external/pretrained
        "$PYTHON" - <<'PY'
from ultralytics import YOLO
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
YOLO("yolo11l.pt")  # Generic COCO checkpoint, not DET07's trained best.pt.
efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
print("Generic pretrained weights ready.")
PY
    )
fi
if (( SETUP_ONLY )); then
    printf 'Setup complete. Next: bash setup_vast.sh --skip-setup --data /path/to/cholectrack20\n'
    exit 0
fi
ARGS=(--det-imgsz "$DET_IMGSZ" --det-batch "$DET_BATCH")
(( !REUSE_DIR14 )) || ARGS+=(--reuse-dir14)
(( !RESUME )) || ARGS+=(--resume)
"$PYTHON" -B scripts/vast_retrain.py "${ARGS[@]}"
printf 'Completed. The runner printed the experiment/results location above. Log: %s\n' "$LOG_FILE"
