#!/usr/bin/env bash
# Build the pinned GPU environment on the instance and record it.
#   setup_instance.sh RENTAL_JSON CONFIG_JSON ENV_REPORT_DIR
# Python 3.13 via uv; torch from the CUDA index pinned in rental.json; every other
# package from requirements-gpu.txt with hashes and without dependency resolution.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RENTAL="$1"; CONFIG="$2"; REPORT="$3"
UV_VERSION="0.13.12"
jget() { python3 -c 'import json,sys; d=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): d=d[k]
print("" if d is None else d)' "$1" "$2"; }
TORCH_VERSION="$(jget "$RENTAL" torch.version)"
TORCH_INDEX="$(jget "$RENTAL" torch.index_url)"
BACKEND="$(jget "$CONFIG" model.backend)"
mkdir -p "$REPORT"

python3 -m pip install --user --quiet "uv==$UV_VERSION"
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.13
uv venv --python 3.13 "$ROOT/.venv-gpu"
VPY="$ROOT/.venv-gpu/bin/python"
uv pip install --python "$VPY" "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$VPY" --require-hashes --no-deps -r "$ROOT/jobs/lambda/requirements-gpu.txt"
if [[ "$BACKEND" == unsloth ]]; then
  UNSLOTH="$(jget "$RENTAL" unsloth_version)"
  [[ -n "$UNSLOTH" ]] || { echo "config selects unsloth but rental.json has no unsloth_version" >&2; exit 1; }
  uv pip install --python "$VPY" "unsloth==$UNSLOTH"
fi
nvidia-smi >"$REPORT/nvidia-smi.txt" 2>&1 || true
uv pip freeze --python "$VPY" >"$REPORT/pip-freeze.txt"
"$VPY" - >"$REPORT/torch.json" <<'PY'
import json, torch
print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda,
                  "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported()}))
PY
