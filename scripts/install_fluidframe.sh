#!/usr/bin/env bash
# Clone FluidFrame (no pyproject.toml so we can't pip install it directly).
# envs.py adds ./external/fluidframe to sys.path automatically.
set -euo pipefail

DEST="${1:-external/fluidframe}"
if [[ -d "$DEST" ]]; then
    echo "FluidFrame already present at $DEST"
    exit 0
fi
mkdir -p "$(dirname "$DEST")"
git clone --depth 1 https://github.com/sm7610/fluidframe.git "$DEST"
echo "FluidFrame cloned to $DEST"
