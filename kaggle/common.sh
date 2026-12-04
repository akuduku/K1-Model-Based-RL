# Sourced by the Kaggle helpers: paths, the Kaggle CLI, the user name and the kernel id.
KIT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$KIT_DIR/.." && pwd)
KAGGLE=${KAGGLE:-kaggle}   # e.g. KAGGLE=/path/to/venv/bin/kaggle
command -v "$KAGGLE" > /dev/null || { echo "kaggle CLI not found (pip install kaggle, or set KAGGLE=...)" >&2; exit 1; }
KAGGLE_USER=${KAGGLE_USER:-$("$KAGGLE" config view | sed -n 's/^- username: //p')}
[ -n "$KAGGLE_USER" ] || { echo "no Kaggle user name (set KAGGLE_USER)" >&2; exit 1; }
# TASK=stand (default) / getup: train that skill on the fitted model; one kernel per task
# TASK=getup-plan: the model-based get-up planner (mbrl.getup.plan); TASK=getup-track: learn to track its plans;
# TASK=getup-mbrl: both in one session
# TASK=kick-plan / kick-track / kick-mbrl: the same for the walk-and-kick (mbrl.kick)
# TASK=mb-stand: the model-based learner (mbrl.mpc) on standing: the thesis' model-based arm, stage 1
# TASK=grad-bench: speed of gradients through the Python pH plant, GPU against CPU (mbrl.grad.bench)
# TASK=grad-stand: the professor's formula on standing, from scratch (mbrl.grad.train)
# TASK=grad-walk: the same on walking (mbrl.grad.train --task walk, roadmap W5)
# TASK=grad-arm: A1, raise the right arm from the stand policy (mbrl.grad.train --task arm, steps/A1.sh launch)
# TASK=walk: model-based RL, PPO walk on the pH plant from scratch (Full Body rl/walk/train.py, Journal step 20)
# TASK=mujoco-walk: the model-free reference, plain PPO on the team's MuJoCo walk (k1_sprint), kaggle/train_mujoco.py
TASK=${TASK:-stand}
case "$TASK" in
    stand|getup|getup-plan|getup-track|getup-mbrl|kick-plan|kick-track|kick-mbrl|mb-stand|grad-bench|grad-stand|grad-walk|grad-arm|walk) SCRIPT=train_mb.py; DEFAULT_SLUG=mbrl-k1-$TASK; DEFAULT_TIMEOUT=39600 ;;   # 11 h = SESSION_HOURS
    mujoco-walk) SCRIPT=train_mujoco.py; DEFAULT_SLUG=k1-mujoco-walk; DEFAULT_TIMEOUT=39600 ;;   # 11 h; MINUTES = 600 of training
    *) echo "TASK=$TASK: use stand, getup, getup-plan, getup-track, getup-mbrl, kick-plan, kick-track, kick-mbrl, mb-stand, grad-bench, grad-stand, grad-walk, grad-arm, walk or mujoco-walk" >&2; exit 1 ;;
esac
KERNEL_SLUG=${KERNEL_SLUG:-$DEFAULT_SLUG}
KERNEL="$KAGGLE_USER/$KERNEL_SLUG"
