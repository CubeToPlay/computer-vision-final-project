#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"

# A fresh clone can play the saved comparisons with just Python and a browser.
export GRADIO_SERVER_PORT="${GRADIO_SERVER_PORT:-8000}"
if [[ "${1:-}" == "--gallery" || ! -x .ui/bin/python ]]; then
    gallery=../gallery/stationary
    if [[ ! -f "$gallery/index.html" ]]; then
        echo "Missing $gallery/index.html. Check that the gallery is included in your checkout." >&2
        exit 1
    fi
    echo "Open http://127.0.0.1:$GRADIO_SERVER_PORT/ to view the stationary experiments."
    exec python3 -m http.server "$GRADIO_SERVER_PORT" --bind 127.0.0.1 --directory "$gallery"
fi

# Keep Gradio separate from the model environments.
export PIPELINE_PYTHON="${PIPELINE_PYTHON:-$(command -v python)}"
export GRADIO_ANALYTICS_ENABLED=False

# Put temporary video conversions on the same disk as the local runs.
mkdir -p results/runs/.tmp
export TMPDIR="$(cd results/runs/.tmp && pwd -P)"
export GRADIO_TEMP_DIR="$TMPDIR/gradio"
export HF_HUB_CACHE="$PWD/.ui-hub"
export TORCH_HOME="${TORCH_HOME:-$PWD/.ui/torch}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
exec .ui/bin/python user-interface/user_interface.py
