#!/bin/bash
# Download a Runpod run's output (W&B artifact <name>-output, uploaded by kaggle/train_mb.py at the pod's end):
#   POLICIES="<.../Training Polices/pH>" runpod/fetch.sh walk-ph-v1 ["Akos pH Walk"]
# waits until the artifact exists, saves it to $POLICIES/<next number>_<name>/ (else outputs/runpod/<name>/).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
NAME=$1; PROJECT=${2:-Akos pH Walk}; ENTITY=${WANDB_ENTITY:-karl-jahnel-universit-t-leipzig}
PY=${PYTHON:-$HOME/Dokumente/Robotics/venv/bin/python}
if [ -n "${POLICIES:-}" ]; then
    mkdir -p "$POLICIES"
    last=$(find "$POLICIES" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sed -n 's/^\([0-9][0-9]*\)_.*/\1/p' | sort -n | tail -1)
    OUT="$POLICIES/$(( ${last:--1} + 1 ))_$NAME"
else
    OUT="$REPO/outputs/runpod/$NAME"
fi
echo "waiting for W&B artifact $ENTITY/$PROJECT/$NAME-output, then saving to $OUT"
until "$PY" - "$ENTITY/$PROJECT/$NAME-output:latest" "$OUT" <<'PY'
import sys, wandb
try:
    art = wandb.Api().artifact(sys.argv[1])
except Exception:
    sys.exit(1)
art.download(root=sys.argv[2])
print("downloaded", sys.argv[1], "->", sys.argv[2])
PY
do sleep "${POLL:-300}"; done
