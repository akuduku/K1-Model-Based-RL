#!/bin/bash
# M2: Does PPO learn to walk on the pH plant once walk-ph-v1's three suspected mistakes are switched off?
# Runs:   steps/M2.sh check                         the tests (laptop, 1 min): every rl/walk and rl/stand test, with
#                                                   test_v2_switches.py (all switches off = walk-ph-v1 bit for bit)
#         steps/M2.sh smoke                         3 PPO updates of --preset walk-ph-v2 on 16 robots (CPU), a resume
#                                                   with a video and one evaluation (2 min)
#         steps/M2.sh launch [--yes]                show the 10 h Kaggle run walk-ph-v2 (--preset walk-ph-v2, motor
#                                                   profile PROFILE, default k1_skill_cfg = v1's); --yes starts it
#         steps/M2.sh fetch | score                 download it to Training Polices/pH/<N>_walk-ph-v2 | evaluate.py on
#                                                   its last deploy_*.bin (fixed commands, training conditions)
# Needs:  for launch: Full Body and this repo committed and pushed to GitHub (submodule pointer), Kaggle GPU quota.
# Why:    walk-ph-v1 (M1, 10 h, 271.6 M steps) did not walk: 97 % falls, it ended standing still.  Analysis
#         (Training Polices/concepts_brief.md, 7 Dec): the plant can walk (walk_v9 0 % falls on fixed commands under
#         v1's training conditions); the stop rule is not the cause (44.5 vs 43.8 % falls on the training commands);
#         suspects: full commands from update 0 (walk_v9: 44.5 % falls, 1.6 % at half scale), the pH-only energy term
#         (makes the first steps a loss), the start at rest (the team starts with +-1 m/s).
# How:    Full Body rl/walk/train.py --preset walk-ph-v2: energy term off, the team's start velocity, command
#         curriculum from scale 0.3 (+0.1 when <= 20 % of the episodes of the last 50 updates fell).  Everything
#         else as v1.  Plan: Journal step 21 (21-walk-ph-v2-plan.md).  W&B "Akos pH Walk".
#         Read first: Curriculum/command_scale, EpisodeRate/air_time, Metrics/single_support_share,
#         Metrics/speed_along_ratio, Eval/fell on the stand command (v1: 35-50 %).
# Then:   8 Dec 2026, laptop: check 60 passed, 1 skipped (GPU); smoke: 3 updates, the curriculum raises and comes
#         back from a checkpoint, video and evaluation written.  No Kaggle run yet.
set -euo pipefail
. "$(dirname "$0")/common.sh"
NAME=${NAME:-walk-ph-v2}
SLUG=mbrl-k1-walk
PROFILE=${PROFILE:-k1_skill_cfg}
HOURS=${HOURS:-10}
POLICIES=${POLICIES:-$HOME/Dokumente/MA-20261010T160122Z-1-001/Training Polices/pH}
LAUNCH=(KERNEL_SLUG=$SLUG TASK=walk kaggle/run.sh RUN_NAME="$NAME" MOTOR_PROFILE="$PROFILE" HOURS="$HOURS"
        TRAIN_ARGS="--preset walk-ph-v2")

case "${1:-}" in
    check)
        begin
        run "$PY" -m pytest "$FULL_BODY/rl/walk/tests" "$FULL_BODY/rl/stand/tests" -q -p no:cacheprovider
        finish "passed|failed"
        ;;
    smoke)
        STEP="M2-smoke"
        begin
        out="$REPO/outputs/steps/M2"
        rm -rf "$out/walk-v2-smoke" "$out/walk-v2-smoke-resume"
        PH_K1_MOTOR_PROFILE=$PROFILE run "$PY" "$FULL_BODY/rl/walk/train.py" --preset walk-ph-v2 --device cpu \
            --num-envs 16 --iterations 3 --no-wandb --run-name walk-v2-smoke --log-root "$out" --eval-every-min 0 \
            --curriculum-every 1 --curriculum-gate 1.0
        ck=$(ls "$out"/walk-v2-smoke/model_*.pt | sort -V | tail -1)
        PH_K1_MOTOR_PROFILE=$PROFILE run "$PY" "$FULL_BODY/rl/walk/train.py" --preset walk-ph-v2 --device cpu \
            --num-envs 16 --iterations 1 --no-wandb --run-name walk-v2-smoke-resume --log-root "$out" --resume "$ck" \
            --video-every 1 --video-seconds 2 --eval-robots 4 --eval-every-min 0.001
        finish "preset|curriculum|\[video\]|\[eval\] it"
        ;;
    launch)
        cd "$REPO"
        if [ "${2:-}" = "--yes" ]; then
            env "${LAUNCH[@]}"
            echo "started.  When it has ended: steps/M2.sh fetch && steps/M2.sh score"
        else
            echo "This would start a ${HOURS} h Kaggle GPU run '$NAME' (--preset walk-ph-v2, motor profile $PROFILE)" \
                 "on kernel $SLUG.  Nothing was started.  To start it: steps/M2.sh launch --yes"
            DRY_RUN=1 env "${LAUNCH[@]}" | tail -n 12
        fi
        ;;
    fetch)
        cd "$REPO"
        POLICIES="$POLICIES" KERNEL_SLUG=$SLUG TASK=walk kaggle/fetch.sh "$NAME"
        ;;
    score)
        STEP="M2-score"
        begin
        ck=$(find "$POLICIES" "$REPO/outputs/kaggle" -path "*$NAME*" -name 'deploy_*.bin' 2>/dev/null | sort -V | tail -1 || true)
        [ -n "$ck" ] || { echo "no deploy_*.bin of $NAME (steps/M2.sh fetch first)"; exit 1; }
        PH_K1_MOTOR_PROFILE=$PROFILE run "$PY" "$FULL_BODY/rl/walk/evaluate.py" --policy "$ck" -B 64
        finish "fell|speed|command|^ +"
        ;;
    *)
        header
        ;;
esac
