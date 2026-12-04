#!/usr/bin/env bash
# Set up StreamPETR with MDP pruning.
# Clones upstream StreamPETR at the commit MDP was developed on, applies the MDP patch
# (pruning hook registration + optional flash-attn import), and copies in the MDP pruning code and config.
#
# Usage: bash setup_streampetr.sh [TARGET_DIR]   (default: ./StreamPETR)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TARGET=${1:-StreamPETR}
STREAMPETR_REPO=${STREAMPETR_REPO:-https://github.com/exiawsh/StreamPETR.git}
STREAMPETR_COMMIT=a732df7

if [ -e "${TARGET}" ]; then
    echo "${TARGET} already exists; pass another directory or remove it." >&2
    exit 1
fi
git clone "${STREAMPETR_REPO}" "${TARGET}"
cd "${TARGET}"
git checkout -q ${STREAMPETR_COMMIT}
git apply "${HERE}/patches/streampetr_a732df7_mdp.patch"
cp -r "${HERE}/prune" ./prune
cp "${HERE}"/configs/*.py projects/configs/StreamPETR/
mkdir -p ckpts
echo "StreamPETR + MDP is ready in $(pwd)"
