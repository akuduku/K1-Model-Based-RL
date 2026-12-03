#!/bin/bash
# A1: Does the professor's formula find a known answer: raise the right arm to horizontal on a request and hold it?
# Runs:   steps/A1.sh check                         S0-S6 in order on the laptop, stopping at the first missed bar
#                                                   (about 4 h; S4 alone about 1 h)
#         steps/A1.sh answer | chain | tests        S0 the known answer (5 min) | S1 the derivative link by link
#                                                   (10 min) | S2 the tests (15 min)
#         steps/A1.sh window | openloop             S3 one learner window, step by step (3 min) | S4 a window's actions
#                                                   optimised directly, K = 5, 20, 50 (about 1 h)
#         steps/A1.sh baselines                     S5 the start policy, rule A, rule B on the C++ plant (3 seeds x 128
#                                                   robots x 60 s, with pushes and noise; then the quiet world)
#         steps/A1.sh weights | null | laptop       S6 arm_track's weight (15 min) | 20 updates with w_track = 0 |
#                                                   60 min of learning with the chosen weight (W=... to override);
#                                                   both with delta 0.01 (DELTA=...)
#         steps/A1.sh control                       the plain stand cost (no arm task), 20 updates, ROBOTS=64, LR=3e-4, SEED=1,
#                                                   GUARD=0 (no in-run stop: judge with compare):
#                                                   does fine-tuning keep standing? (about 45 min with THREADS=4)
#         steps/A1.sh compare RUN...                the start policy and each run's last network on the same fixed
#                                                   pushes (S5's 3 seeds x 128 robots): the in-run evaluation goes on
#                                                   with new pushes every call, so start and update 20 differ by luck
#         steps/A1.sh launch [--yes]                show the Kaggle run grad-arm-v1 (T4, 6 h); --yes starts it
#         steps/A1.sh fetch | score                 download it when it has ended | score it (C++ plant, MuJoCo,
#                                                   the shoulder's energy on the Python plant)
# Needs:  policies/grad-stand-v1c_80.pt (sha256 65fe97de39521b6fd75917abcc2eb28dc54c437de352b83fbfb36a82f2902419,
#         grad-stand-v1c update 80) and steps/A1_spreads.json (S0's spreads) in git; for launch: both repositories
#         committed and pushed, the submodule external/full-body on the Full Body commit with rl/arm, GPU quota, the
#         author's yes
# Why:    walking from scratch (W5-W5c) never stepped, and a failure there cannot tell a wrong derivative from a hard
#         task.  A1 has an answer known before anything learns: the right shoulder's PD spring (kp 3.95 N.m/rad)
#         against 1.55 N.m of gravity at horizontal, so "target = horizontal" sags 21 deg (rule A) and
#         "target = horizontal + 1.55/kp" holds (rule B, action -2.21).
# How:    Full Body rl/arm (the task once, for both plants: request, reference tau 0.35 s, cost against the reference
#         pose x_opt, scores), mbrl/grad/arm_env.py (the Python plant), mbrl/grad/warm.py (the stand policy, one input
#         more with weight 0), train.py --task arm, mbrl/grad/arm_checks.py (S0, S1, S3, S4, S6's weight, the bars).
#         Design: docs/designs/a1_arm_raise_design.md.  Bars (D9):
#         S0 numbers written, reference <= 6 rad/s;  S1 rel. error <= 1e-6, predicted zeros exactly 0, sign;
#         S2 the 73-input network = the stand policy (<= 1e-6), replay = one graph, both plants' terms within 1e-5;
#         S3 the ankles' derivative not 0 after the switch;  S4 at K = 50 the hold action within 0.11 of rule B's;
#         S5 rule A 15-30 deg low, rule B within 5 deg;  S6 a weight with the raising robots' gradients 1-3 x the
#         batch median; with w_track = 0 and in the laptop run the stand guard holds (no raise asked and the arm's
#         reference back home: falls <= start + 2 points, watts <= start + 10 %); in the laptop run the hold error
#         falls.  (Guard and delta decided 3 Dec, after the first null run: see Then.)
#         Kaggle (S7): hold within 5 deg of horizontal, the same stand guard.
# Then:   3 Dec 2026, laptop (no tag yet).  S0 rule A sags 20.6 deg, rule B -2.212 holds, reference 4.36 rad/s.
#         S1 all links within 1e-6, the zeros exact.  S3 ankles 2.78e-4 after the switch (shoulder 40x larger).
#         S4 K = 50: -2.267 against -2.212 (0.055); K = 20: 0.123 (the window ends inside the raise); the old stand
#         cost stops the arm 8-10 deg short.
set -euo pipefail
. "$(dirname "$0")/common.sh"
NAME=grad-arm-v1
SLUG=mbrl-k1-grad-arm
START=policies/grad-stand-v1c_80.pt
ARM=(--task arm --init-from "$START" --arm-spreads steps/A1_spreads.json --freeze-normalizer --strict --stop-guard)

bar() { run "$PY" -m mbrl.grad.arm_checks bars "$@"; }
chosen_w() {
    "$PY" -c "import json,sys; w=json.load(open('outputs/steps/A1/weights.json'))['chosen']; sys.exit('no weight chosen (S6)') if w is None else print(w)"
}

answer()    { run "$PY" -m mbrl.grad.arm_checks answer && bar S0; }
chain()     { run "$PY" -m mbrl.grad.arm_checks chain && bar S1; }
tests() {
    run "$PY" -m pytest tests/test_grad_arm.py tests/test_grad_train.py tests/test_grad.py -q -p no:cacheprovider &&
    run "$PY" -m pytest "$FULL_BODY/rl/arm/tests" "$FULL_BODY/ph_k1/tests/test_ledger.py" -q -p no:cacheprovider
}
window()    { run "$PY" -m mbrl.grad.arm_checks window && bar S3; }
openloop()  { run "$PY" -m mbrl.grad.arm_checks openloop && bar S4; }
baselines() {
    local out="$REPO/outputs/steps/A1" spreads="$REPO/steps/A1_spreads.json" start="$REPO/$START"
    for row in start A B; do
        local rule=(); [ "$row" = start ] || rule=(--rule "$row")
        run "$PY" "$FULL_BODY/rl/arm/evaluate.py" --policy "$start" --spreads "$spreads" "${rule[@]}" -B 128 --seeds 3 \
            --json "$out/baselines_$row.json" || return 1
    done
    bar S5 || return 1
    for row in start A B; do      # the quiet world: the same rows without pushes, noise and gain errors (not a bar)
        local rule=(); [ "$row" = start ] || rule=(--rule "$row")
        run "$PY" "$FULL_BODY/rl/arm/evaluate.py" --policy "$start" --spreads "$spreads" "${rule[@]}" -B 128 --seeds 3 \
            --quiet --json "$out/baselines_${row}_quiet.json" || return 1
    done
}
weights()   { run "$PY" -m mbrl.grad.arm_checks weights && bar S6-weight; }
null() {
    local name="a1-null-$(date +%m%d-%H%M)"
    run "$PY" -m mbrl.grad.train "${ARM[@]}" --w-track 0 --delta "${DELTA:-0.01}" --robots 16 --steps 20 \
        --iterations 20 --eval-robots 64 --eval-every-min 0 --threads "${THREADS:-1}" --dtype float64 --seed 1 --no-wandb --run-name "$name"
    bar S6-null --run "$name"
}
control() {
    local name="a1-control-${ROBOTS:-64}-lr${LR:-3e-4}-s${SEED:-1}-$(date +%m%d-%H%M)" a args=()
    for a in "${ARM[@]}"; do [ "${GUARD:-1}" = 0 ] && [ "$a" = --stop-guard ] && continue; args+=("$a"); done
    run "$PY" -m mbrl.grad.train "${args[@]}" --arm-cost stand+track --w-track 0 --delta "${DELTA:-0.01}" --lr "${LR:-3e-4}" \
        --robots "${ROBOTS:-64}" --steps 20 --iterations 20 --eval-robots 64 --eval-every-min 0 \
        --threads "${THREADS:-1}" --dtype float64 --seed "${SEED:-1}" --no-wandb --run-name "$name"
    [ "${GUARD:-1}" = 0 ] || bar S6-null --run "$name"
}
compare() {
    local out="$REPO/outputs/steps/A1/compare" spreads="$REPO/steps/A1_spreads.json" r m
    mkdir -p "$out"
    run "$PY" "$FULL_BODY/rl/arm/evaluate.py" --policy "$REPO/$START" --spreads "$spreads" -B 128 --seeds 3 \
        --json "$out/start.json" || return 1
    for r in "$@"; do
        m=$(ls "$REPO/logs/$r"/model_*.pt | sort -V | tail -1)
        run "$PY" "$FULL_BODY/rl/arm/evaluate.py" --policy "$m" --spreads "$spreads" -B 128 --seeds 3 \
            --json "$out/$r.json" || return 1
    done
    "$PY" - "$out" start "$@" <<'PY' | tee -a "$LOG"
import json, sys
out, names = sys.argv[1], sys.argv[2:]
print(f"{'policy (3 seeds x 128 robots, the same pushes)':52s} fell  settled fell  settled W  W")
for n in names:
    m = json.load(open(f"{out}/{n}.json"))["mean"]
    print(f"{n:52s} {100*m['fell']:4.1f} % {100*m['fell_settled']:9.1f} % {m['watts_settled']:8.2f} {m['watts']:5.2f}")
PY
}
laptop() {
    local name="a1-laptop-$(date +%m%d-%H%M)" w=${W:-$(chosen_w)}
    run "$PY" -m mbrl.grad.train "${ARM[@]}" --w-track "$w" --delta "${DELTA:-0.01}" --robots 16 --steps 20 \
        --minutes "${MINUTES:-60}" --eval-robots 64 --eval-every-min 20 --threads "${THREADS:-1}" --dtype float64 --seed 1 --no-wandb \
        --run-name "$name"
    bar S6-laptop --run "$name"
}

case "${1:-}" in
    check)
        begin
        answer && chain && tests && window && openloop && baselines && weights && null && laptop \
            || { echo "A1 check stopped: a stage missed its bar or failed (see above)" | tee -a "$LOG"; }
        finish "^\[S[0-9]|passed|failed|stopped|seed [0-9]+:|on the pH plant"
        ;;
    answer | chain | tests | window | openloop | baselines | weights | null | control | laptop)
        STEP="A1-$1"
        begin
        "$1" || echo "A1 $1: missed its bar or failed" | tee -a "$LOG"
        finish "^\[S[0-9]|passed|failed|missed|seed [0-9]+:|on the pH plant|\[weights\]|stop guard|done after"
        ;;
    compare)
        STEP="A1-compare"
        begin
        shift
        compare "$@" || echo "A1 compare: failed" | tee -a "$LOG"
        finish "on the pH plant|failed|^policy|^start|^a1-"
        ;;
    launch)
        cd "$REPO"
        W=${W:-$(chosen_w)}
        # fine-tuning settings (laptop S6/control, 3 Dec): small steps from the start (delta 0.01, lr 6e-5, no shrinking),
        # and 256 evaluation robots every 40 min (about 8 min each on the CPU) so the stand guard's 2 points are about 5 robots
        KAGGLE_ARGS=${KAGGLE_ARGS:-"--delta 0.01 --lr 6e-5 --eval-robots 256 --eval-every-min 40"}
        if [ "${2:-}" = "--yes" ]; then
            KERNEL_SLUG=$SLUG TASK=grad-arm kaggle/run.sh HOURS=${HOURS:-6} RUN_NAME=$NAME TRAIN_ARGS="--seed 1 --w-track $W $KAGGLE_ARGS"
            echo "started.  When it has ended: steps/A1.sh fetch && steps/A1.sh score"
        else
            echo "This would start a ${HOURS:-6} h Kaggle GPU run '$NAME' (A1 from grad-stand-v1c update 80, seed 1, w_track $W) on kernel $SLUG."
            echo "Nothing was started.  To start it: steps/A1.sh launch --yes"
            DRY_RUN=1 KERNEL_SLUG=$SLUG TASK=grad-arm kaggle/run.sh HOURS=${HOURS:-6} RUN_NAME=$NAME \
                TRAIN_ARGS="--seed 1 --w-track $W $KAGGLE_ARGS" | tail -n 8
        fi
        ;;
    fetch)
        cd "$REPO"
        KERNEL_SLUG=$SLUG TASK=grad-arm kaggle/fetch.sh "$NAME"
        ;;
    score)
        STEP="A1-score"
        begin
        run "$PY" -m mbrl.grad.score "$NAME"
        finish "best in-run|hold|raises|MuJoCo|rule|start|^\|"
        ;;
    *)
        header
        ;;
esac
