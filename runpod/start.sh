#!/bin/bash
# The job of a Runpod GPU pod: one training run of the kit (kaggle/train_mb.py) and the pod deletes itself at the end.
# Started by the pod's command (see runpod/README.md):
#   curl -sL https://raw.githubusercontent.com/akuduku/K1-Model-Based-RL/<commit>/runpod/start.sh | bash
# Settings come as pod env MBRL_SET_<NAME>=<value> (TASK, RUN_NAME, HOURS, WALK_COMMAND_SCALE, MOTOR_PROFILE, BRANCH, ...);
# secret: WANDB_API_KEY (Runpod secret); the repos are public (MBRL_PUBLIC_REPOS=1).
set -u
export MBRL_WORK=${MBRL_WORK:-/workspace/out} MBRL_PUBLIC_REPOS=1 PIP_BREAK_SYSTEM_PACKAGES=1 \
       TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6} DEBIAN_FRONTEND=noninteractive
mkdir -p "$MBRL_WORK"
echo "[pod] $(date -u +%FT%TZ) pod $RUNPOD_POD_ID, $(nvidia-smi --query-gpu=name --format=csv,noheader), nvcc: $(nvcc --version 2>/dev/null | tail -1 || echo none)"
apt-get update -qq > /dev/null 2>&1; apt-get install -y -qq git curl > /dev/null 2>&1
commit=${MBRL_SET_BRANCH:-main}
curl -sfL "https://raw.githubusercontent.com/akuduku/K1-Model-Based-RL/$commit/kaggle/train_mb.py" -o /tmp/train_mb.py
# 11.5 h hard cap: train_mb.py stops training on its own budget; this only guards a hang
timeout 41400 python -u /tmp/train_mb.py
code=$?
echo "[pod] train_mb.py exit $code"
# train_mb.py deletes the pod at its end; if it never got that far (download failed, timeout kill), do it here
runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl pod delete "$RUNPOD_POD_ID"
