#!/usr/bin/env bash
set -e

# Always launch from the project root
cd "$(dirname "$0")/.."

# Qt display configuration
export QT_QPA_PLATFORM=eglfs
export QT_QPA_EGLFS_INTEGRATION=eglfs_kms
export QT_QPA_EGLFS_ROTATION=180

# Match touchscreen coordinates to the rotated display
export QT_QPA_LIBINPUT_TOUCH_MATRIX="-1 0 1 0 -1 1"

# Launch the UI
exec python -m ui.app "$@"
