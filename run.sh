#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONHOME PYTHONPATH
venv=".venv312"
py="$venv/bin/python"
is312() {
  "$1" -c 'import sys; sys.exit(sys.version_info[:2] != (3,12))' >/dev/null 2>&1
}
if ! is312 "$py"; then
  if [ -d "$venv" ]; then
    echo 'The previous .venv312 is incomplete or incompatible. Rename that folder and rerun bash run.sh.'
    exit 1
  fi
  for interpreter in "${PYTHON:-python3.12}" python3.12 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 python3; do
    if is312 "$interpreter"; then
      "$interpreter" -m venv "$venv"
      break
    fi
  done
  if ! is312 "$py"; then
    echo 'Preparing a local Python 3.12 runtime. Your default Python stays unchanged.'
    if command -v uv >/dev/null; then
      uvbin="$(command -v uv)"
    else
      python3 -m venv .bootstrap
      .bootstrap/bin/python -m pip install uv
      uvbin="$PWD/.bootstrap/bin/uv"
    fi
    export UV_PYTHON_INSTALL_DIR="$PWD/.python-runtime"
    "$uvbin" venv --managed-python --python 3.12 --seed "$venv" || {
      echo 'Could not download Python. If Homebrew is available, run brew install python@3.12 and retry bash run.sh.'
      exit 1
    }
  fi
fi
is312 "$py" || { echo 'Python 3.12 is required.'; exit 1; }
"$py" -V
if ! cmp -s requirements.txt "$venv/installed.txt"; then
  "$py" -m pip install --only-binary=:all: -r requirements.txt
  "$py" -m pip check
  cp requirements.txt "$venv/installed.txt"
fi
if [ "$(uname -s)" = Darwin ]; then
  for lib in /opt/homebrew/opt/libomp/lib /usr/local/opt/libomp/lib; do
    if [ -f "$lib/libomp.dylib" ]; then
      export DYLD_FALLBACK_LIBRARY_PATH="$lib:${DYLD_FALLBACK_LIBRARY_PATH:-/usr/local/lib:/usr/lib}"
      break
    fi
  done
fi
"$py" -X faulthandler preflight.py
if [ "${1:-}" = "--check" ]; then exit 0; fi
exec "$py" -X faulthandler launch.py
