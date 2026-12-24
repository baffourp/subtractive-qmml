#!/bin/bash
# Build the Python environment for this package.
#
#     ./bootstrap_env.sh [target-dir]        # default: ./venv
#
# torch is installed first and alone, so pip picks the build that matches
# the hardware. MACE downloads the model weights to ~/.cache/mace on first
# use; on a machine without network access, copy that directory over.

set -euo pipefail
TARGET="${1:-./venv}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' || {
    echo "ERROR: need python >= 3.9. Set PYTHON=/path/to/python3" >&2
    exit 1
}

"$PY" -m venv "$TARGET"
# shellcheck disable=SC1091
source "$TARGET/bin/activate"
python -m pip install --upgrade pip wheel
python -m pip install "torch<2.16"
python -m pip install -e "$HERE[ml,dev]"
python -m pip list --format=freeze > "$HERE/requirements-lock.txt"

python "$HERE/scripts/preflight.py" --orca "${ORCA_BIN:-}" || {
    echo "preflight reported blocking problems (see above)" >&2
    exit 1
}
echo "Environment ready:  source $TARGET/bin/activate"
