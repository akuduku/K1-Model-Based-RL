#!/bin/bash
# M1: Does PPO learn to walk from scratch on the pH plant alone (model-based RL, the method since 4 Dec 2026)?
# Runs:   steps/M1.sh check                         the tests (laptop, 1 min): mirror vs the team's, guards, energy book
#         steps/M1.sh smoke                         3 PPO updates on 16 robots (CPU, 1 min), then a resume with a video,
#                                                   the Hamiltonian figure and one evaluation (2 min)
#         steps/M1.sh speed [--yes]                 show the 20-minute Kaggle speed test walk-ph-speed (T4: steps per
#                                                   second, GPU memory, setup minutes -> go/no-go); --yes starts it
#         steps/M1.sh launch [--yes]                show session 1 of walk-ph-v1 (stand stage, command scale 0, 11 h);
#                                                   --yes starts it.  Later sessions: SCALE=0.5 RESUME=walk-ph-v1
#                                                   NAME=walk-ph-v1b steps/M1.sh launch
#         steps/M1.sh fetch | score                 download a run when it has ended | rl/walk/evaluate.py on it
# Needs:  for speed/launch: Full Body and this repo committed and pushed (submodule pointer), GPU quota (27 h on 4 Dec)
# Why:    the gradient method did not step (W5-W5c: air_time has no derivative); the method is now PPO trained only on
#         pH-model experience, the team's walk rewards (Full Body rl/walk/task.py), v = F_w(y) through the joint targets.
# How:    Full Body rl/walk/train.py on WalkEnv; PPO as the team's k1_skill_ppo_cfg with their mirror map; NaN guard,
#         energy book, gradient norms in W&B "Akos pH Walk".  Design: Offline notes rl_policy_briefs/mbrl_ph/
#         walk_kaggle/walk_ph_first_run.md; Journal step 20.  Pass mark: <= 5 % falls per command, <= 0.15 m/s.
# Then:   4 Dec 2026, laptop: check 49 passed; smoke: 3 updates in 4 s, resume restores command scale 0, video +
#         Hamiltonian figure + evaluation written; the random policy's energy book leaves 33 % unbooked (jerky
#         targets; never a gain).  No Kaggle run yet.
set -euo pipefail
. "$(dirname "$0")/common.sh"
NAME=${NAME:-walk-ph-v1}
SLUG=mbrl-k1-walk
SCALE=${SCALE:-0}

case "${1:-}" in
    check)
        begin
        run "$PY" -m pytest "$FULL_BODY/rl/walk/tests" "$FULL_BODY/rl/stand/tests" -q -p no:cacheprovider
        finish "passed|failed"
        ;;
    smoke)
        STEP="M1-smoke"
        begin
        out="$REPO/outputs/steps/M1"
        run "$PY" "$FULL_BODY/rl/walk/train.py" --device cpu --num-envs 16 --iterations 3 --no-wandb \
            --run-name walk-smoke --log-root "$out" --eval-every-min 0
        ck=$(ls "$out"/walk-smoke/model_*.pt | sort -V | tail -1)
        run "$PY" "$FULL_BODY/rl/walk/train.py" --device cpu --num-envs 16 --iterations 1 --no-wandb \
            --run-name walk-smoke-resume --log-root "$out" --resume "$ck" --video-every 1 --video-seconds 2 \
            --eval-robots 4 --eval-every-min 0.001
        finish "iterations in|curriculum|\[video\]|\[eval\] it"
        ;;
    speed)
        cd "$REPO"
        if [ "${2:-}" = "--yes" ]; then
            KERNEL_SLUG=$SLUG TASK=walk kaggle/run.sh HOURS=0.33 RUN_NAME=walk-ph-speed WALK_COMMAND_SCALE=0
            echo "started.  Read Perf/total_fps, Perf/gpu_mem_GB and the setup minutes in W&B 'Akos pH Walk'."
        else
            echo "This would start a 20-minute Kaggle GPU run 'walk-ph-speed' on kernel $SLUG.  Nothing was started."
            echo "To start it: steps/M1.sh speed --yes"
            DRY_RUN=1 KERNEL_SLUG=$SLUG TASK=walk kaggle/run.sh HOURS=0.33 RUN_NAME=walk-ph-speed WALK_COMMAND_SCALE=0 \
                | tail -n 8
        fi
        ;;
    launch)
        cd "$REPO"
        resume=()
        [ -n "${RESUME:-}" ] && resume=("RESUME=$RESUME")
        if [ "${2:-}" = "--yes" ]; then
            KERNEL_SLUG=$SLUG TASK=walk kaggle/run.sh RUN_NAME="$NAME" WALK_COMMAND_SCALE="$SCALE" MOTOR_PROFILE="${PROFILE:-}" ${HOURS:+HOURS=$HOURS} "${resume[@]}"
            echo "started.  When it has ended: steps/M1.sh fetch && steps/M1.sh score"
        else
            echo "This would start an 11 h Kaggle GPU run '$NAME' (command scale $SCALE${RESUME:+, resuming $RESUME})" \
                 "on kernel $SLUG.  Nothing was started.  To start it: steps/M1.sh launch --yes"
            DRY_RUN=1 KERNEL_SLUG=$SLUG TASK=walk kaggle/run.sh RUN_NAME="$NAME" WALK_COMMAND_SCALE="$SCALE" MOTOR_PROFILE="${PROFILE:-}" ${HOURS:+HOURS=$HOURS} \
                "${resume[@]}" | tail -n 8
        fi
        ;;
    fetch)
        cd "$REPO"
        KERNEL_SLUG=$SLUG TASK=walk kaggle/fetch.sh "$NAME"
        ;;
    score)
        STEP="M1-score"
        begin
        ck=$(find "$REPO/outputs/kaggle/$NAME" -name 'deploy_*.bin' 2>/dev/null | sort -V | tail -1 || true)
        [ -n "$ck" ] || { echo "no deploy_*.bin of $NAME under outputs/kaggle/$NAME (steps/M1.sh fetch first)"; exit 1; }
        run "$PY" "$FULL_BODY/rl/walk/evaluate.py" --policy "$ck" -B 64
        finish "fell|speed|command|^ +"
        ;;
    *)
        header
        ;;
esac
