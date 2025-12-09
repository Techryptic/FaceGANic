#!/usr/bin/env bash

set -euo pipefail

### --- TOGGLES ---
USE_VENV=0        # 1 = create/use /workspace/venv (recommended); 0 = install system-wide
INSTALL_XVFB=0    # 1 = install xvfb for Tk/customtkinter on headless servers; 0 = skip

### --- CONSTANTS ---
PYTHON="python3.10"
CUDA_VER="11.8"
CUDA_ROOT="/usr/local/cuda-${CUDA_VER}"
CACHE_DIR="/root/.cache/dlcta"
LOG="/var/log/dlcta-prep.log"
REQ_FILE="/opt/dlcta/requirements.txt"
PIP_INDEX_EXTRA="--extra-index-url https://download.pytorch.org/whl/cu118"

mkdir -p "$(dirname "$LOG")" "$CACHE_DIR" /opt/dlcta
touch "$LOG"
exec > >(tee -a "$LOG") 2>&1

echo "==> DLCta PREP starting at $(date -u +%FT%TZ)"

if [[ $EUID -ne 0 ]]; then
  echo "Please run as root: sudo bash prep_dlcta.sh"
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive

have_cmd() { command -v "$1" >/dev/null 2>&1; }
ensure_line() { local l="$1" f="$2"; touch "$f"; grep -Fxq "$l" "$f" || echo "$l" >> "$f"; }

download_cached() {
  # args: URL DEST
  local url="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  if [[ -f "$dest" ]]; then
    echo "  - Using cached $(basename "$dest")"
    return 0
  fi
  echo "  - Downloading $(basename "$dest")"
  if ! curl -fL "$url" -o "$dest"; then
    echo "  - Download failed for: $url"
    return 1
  fi
}

# 0) Verify NVIDIA driver
echo "==> Checking NVIDIA driver with nvidia-smi"
if ! have_cmd nvidia-smi; then
  echo "!! nvidia-smi not found. Install NVIDIA 550 driver, reboot, and re-run:"
  echo "   apt-get update && apt-get install -y nvidia-driver-550 nvidia-utils-550 && reboot"
  exit 1
fi
nvidia-smi >/dev/null || { echo "!! nvidia-smi failed. Reinstall driver 550, reboot, and rerun."; exit 1; }

# 1) System packages
echo "==> Installing system prerequisites"
apt-get update
apt-get install -y \
  curl wget ca-certificates unzip nano build-essential g++ \
  python3.10 python3.10-dev python3.10-venv python3-pip python3-tk tk-dev \
  libgomp1 libopenblas-dev \
  $( (( INSTALL_XVFB )) && echo xvfb )

# 2) CUDA 11.8 (toolkit only)
echo "==> Ensuring CUDA ${CUDA_VER} toolkit (no driver)"
CUDA_RUN_URL="https://developer.download.nvidia.com/compute/cuda/11.8.0/local_installers/cuda_11.8.0_520.61.05_linux.run"
CUDA_RUN_PATH="${CACHE_DIR}/cuda_11.8.0_520.61.05_linux.run"

if [[ -d "$CUDA_ROOT" ]]; then
  echo "  - CUDA ${CUDA_VER} already present at $CUDA_ROOT"
else
  download_cached "$CUDA_RUN_URL" "$CUDA_RUN_PATH"
  sh "$CUDA_RUN_PATH" --toolkit --silent --override
fi

# Env vars (persist + current)
ensure_line "export PATH=/usr/local/cuda-${CUDA_VER}/bin:\$PATH" /etc/profile.d/cuda-${CUDA_VER}.sh
ensure_line "export LD_LIBRARY_PATH=/usr/local/cuda-${CUDA_VER}/lib64:\$LD_LIBRARY_PATH" /etc/profile.d/cuda-${CUDA_VER}.sh
chmod 644 /etc/profile.d/cuda-${CUDA_VER}.sh
export PATH="/usr/local/cuda-${CUDA_VER}/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-${CUDA_VER}/lib64:${LD_LIBRARY_PATH:-}"

if have_cmd nvcc; then nvcc -V || true; else echo "!! nvcc not found after CUDA install"; exit 1; fi

# 3) cuDNN 8.9.6 with fallback to 8.9.7 (for CUDA 11.x)
echo "==> Installing cuDNN for CUDA ${CUDA_VER}"
CUDNN_896_URL="https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/linux-x86_64/cudnn-linux-x86_64-8.9.6.50_cuda11-archive.tar.xz"
CUDNN_897_URL="https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/linux-x86_64/cudnn-linux-x86_64-8.9.7.29_cuda11-archive.tar.xz"
CUDNN_TXZ="${CACHE_DIR}/cudnn-cu11.tar.xz"
CUDNN_TMP="${CACHE_DIR}/cudnn-cu11"

if [[ -f "$CUDA_ROOT/include/cudnn.h" ]]; then
  echo "  - cuDNN already present."
else
  mkdir -p "$CUDNN_TMP"
  if ! download_cached "$CUDNN_896_URL" "$CUDNN_TXZ"; then
    echo "  - Trying fallback cuDNN 8.9.7 for CUDA 11"
    download_cached "$CUDNN_897_URL" "$CUDNN_TXZ"
  fi
  rm -rf "$CUDNN_TMP"
  mkdir -p "$CUDNN_TMP"
  tar -xJf "$CUDNN_TXZ" -C "$CUDNN_TMP" --strip-components=1
  cp -f "$CUDNN_TMP"/include/cudnn*.h "$CUDA_ROOT/include"
  cp -f "$CUDNN_TMP"/lib/libcudnn*.so* "$CUDA_ROOT/lib64"
  chmod a+r "$CUDA_ROOT"/include/cudnn*.h "$CUDA_ROOT"/lib64/libcudnn*
fi
echo "/usr/local/cuda-${CUDA_VER}/lib64" > /etc/ld.so.conf.d/cuda-${CUDA_VER}.conf
ldconfig

# 4) Python environment (venv optional)
echo "==> Setting up Python environment (USE_VENV=${USE_VENV})"
VENV_DIR="/workspace/venv"
if (( USE_VENV )); then
  mkdir -p /workspace
  if [[ ! -d "$VENV_DIR" ]]; then
    $PYTHON -m venv "$VENV_DIR"
  fi
  PY_BIN="${VENV_DIR}/bin/python"
  PIP_BIN="${VENV_DIR}/bin/pip"
  PIP_BSP=""          # not needed in venv
  PIP_IGNORE=""       # not needed in venv
else
  PY_BIN="$PYTHON"
  PIP_BIN="python3.10 -m pip"
  PIP_BSP="--break-system-packages"   # allow system-site writes
  PIP_IGNORE="--ignore-installed"     # don't try to uninstall apt packages
fi

# 5) Upgrade pip/setuptools/wheel
echo "==> Upgrading pip/setuptools/wheel"
# shellcheck disable=SC2086
$PIP_BIN install $PIP_BSP $PIP_IGNORE --upgrade pip setuptools wheel

# 6) Write your requirements pins and install
echo "==> Writing requirements to ${REQ_FILE}"
cat > "$REQ_FILE" <<'REQS'
absl-py==2.3.1
addict==2.4.0
albumentations==1.3.1
astunparse==1.6.3
basicsr==1.4.2
beautifulsoup4==4.13.4
bidict==0.23.1
blinker==1.9.0
cachetools==5.5.2
certifi==2025.7.14
charset-normalizer==3.4.2
click==8.2.1
cmake==4.0.3
coloredlogs==15.0.1
contourpy==1.3.2
customtkinter==5.2.2
cycler==0.12.1
Cython==3.1.2
darkdetect==0.8.0
easydict==1.13
facexlib==0.3.0
filelock==3.18.0
filterpy==1.4.5
Flask==3.1.1
flask-io==1.14.3
Flask-SocketIO==5.5.1
flatbuffers==25.2.10
fonttools==4.59.0
future==1.0.0
gast==0.4.0
gdown==5.2.0
gfpgan==1.3.8
google-auth==2.40.3
google-auth-oauthlib==1.0.0
google-pasta==0.2.0
grpcio==1.74.0
h11==0.16.0
h5py==3.14.0
humanfriendly==10.0
idna==3.10
imageio==2.37.0
insightface==0.7.3
itsdangerous==2.2.0
jax==0.4.38
jaxlib==0.4.38
Jinja2==3.1.6
joblib==1.5.1
keras==2.12.0
kiwisolver==1.4.8
lazy_loader==0.4
libclang==18.1.1
lit==18.1.8
llvmlite==0.44.0
lmdb==1.7.2
Markdown==3.8.2
MarkupSafe==3.0.2
marshmallow==2.21.0
matplotlib==3.10.3
ml_dtypes==0.5.1
mpmath==1.3.0
networkx==3.4.2
numba==0.61.2
numpy==1.24.3
oauthlib==3.3.1
onnx==1.16.0
onnxruntime-gpu==1.16.3
opencv-python==4.8.1.78
opencv-python-headless==4.11.0.86
opennsfw2==0.10.2
opt_einsum==3.4.0
packaging==25.0
pillow==11.3.0
platformdirs==4.3.8
prettytable==3.16.0
protobuf==4.23.2
psutil==5.9.8
pyasn1==0.6.1
pyasn1_modules==0.4.2
pyparsing==3.2.3
PySocks==1.7.1
python-dateutil==2.9.0.post0
python-engineio==4.12.2
python-socketio==5.13.0
PyYAML==6.0.2
qudida==0.0.4
requests==2.32.4
requests-oauthlib==2.0.0
rsa==4.9.1
scikit-image==0.25.2
scikit-learn==1.7.1
scipy==1.15.3
simple-websocket==1.1.0
six==1.17.0
soupsieve==2.7
sympy==1.14.0
tb-nightly==2.21.0a20250724
tensorboard==2.12.3
tensorboard-data-server==0.7.2
tensorflow==2.12.1
tensorflow-estimator==2.12.0
tensorflow-io-gcs-filesystem==0.37.1
termcolor==3.1.0
threadpoolctl==3.6.0
tifffile==2025.5.10
tk==0.1.0
tkinterdnd2==0.4.2
tomli==2.2.1
torch==2.0.1+cu118
torchvision==0.15.2+cu118
tqdm==4.66.4
triton==2.0.0
typing_extensions==4.5.0
urllib3==2.5.0
wcwidth==0.2.13
Werkzeug==3.1.3
wrapt==1.14.1
wsproto==1.2.0
yapf==0.43.0
GPUtil
REQS

echo "==> Installing build helpers (NumPy + Cython first for insightface)"
# shellcheck disable=SC2086
$PIP_BIN install $PIP_BSP $PIP_IGNORE "numpy>=1.23.5,<2" cython

echo "==> Installing full requirements (cu118 index for torch/vision pins)"
# shellcheck disable=SC2086
if ! $PIP_BIN install $PIP_BSP $PIP_IGNORE $PIP_INDEX_EXTRA -r "$REQ_FILE"; then
  echo "==> Bulk install failed; retrying core GPU stack explicitly"
  # shellcheck disable=SC2086
  $PIP_BIN install $PIP_BSP $PIP_IGNORE $PIP_INDEX_EXTRA torch==2.0.1+cu118 torchvision==0.15.2+cu118
  # shellcheck disable=SC2086
  $PIP_BIN install $PIP_BSP $PIP_IGNORE onnxruntime-gpu==1.16.3 tensorflow==2.12.1 insightface==0.7.3
  # shellcheck disable=SC2086
  $PIP_BIN install $PIP_BSP $PIP_IGNORE $PIP_INDEX_EXTRA -r "$REQ_FILE"
fi

# 7) Quick import checks (non-fatal)
echo "==> Verifying GPU libraries (non-fatal checks)"
$PYTHON - <<'PY'
def check(label, code):
    try:
        exec(code, {})
        print(f"[OK] {label}")
    except Exception as e:
        print(f"[WARN] {label}: {e}")
check("torch + CUDA", "import torch; print(torch.__version__, 'cuda?', torch.cuda.is_available())")
check("tensorflow GPUs", "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))")
check("onnxruntime providers", "import onnxruntime as ort; print(ort.__version__, ort.get_available_providers())")
check("insightface import", "import insightface; print(insightface.__version__)")
PY

# 8) Convenience: env helper
echo "==> Writing helper env script at /usr/local/bin/dlcta-env"
cat > /usr/local/bin/dlcta-env <<EOF
#!/usr/bin/env bash
export PATH=/usr/local/cuda-${CUDA_VER}/bin:\$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-${CUDA_VER}/lib64:\${LD_LIBRARY_PATH:-}
$( (( USE_VENV )) && echo "source /workspace/venv/bin/activate" )
echo "Environment ready. Now run: python /path/to/web_server.py"
EOF
chmod +x /usr/local/bin/dlcta-env

echo "==> PREP COMPLETE."
echo "Next steps (manual, later):"
echo "  1) scp your ZIP to the server and unzip it (e.g., into /workspace/DLC)."
if (( USE_VENV )); then
  echo "  2) source /workspace/venv/bin/activate   # or run: dlcta-env"
else
  echo "  2) (system Python already primed)        # or run: dlcta-env"
fi
echo "  3) Run your app:"
echo "       python /path/to/web_server.py"
echo "     If Tk/customtkinter complains about DISPLAY on a headless server:"
echo "       xvfb-run -a python /path/to/web_server.py"
