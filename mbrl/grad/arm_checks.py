r"""A1 (arm raise, a known-answer test): the laptop checks before and around training.  No training here.

    python -m mbrl.grad.arm_checks answer        # S0: the known answer, measured in the pH plant
    python -m mbrl.grad.arm_checks chain         # S1: the derivative, followed link by link
    python -m mbrl.grad.arm_checks window        # S3: one window of the learner, step by step
    python -m mbrl.grad.arm_checks openloop      # S4: a window's actions optimised directly, K = 5, 20, 50
    python -m mbrl.grad.arm_checks weights       # S6: arm_track's weight against the batch's gradient median
    python -m mbrl.grad.arm_checks bars S0       # a stage's bars from its saved numbers (exit 1 on a miss)

answer (S0): 12 quiet robots on the differentiable plant (mbrl/grad/arm_env.py, float64), the stand policy
(grad-stand-v1c update 80) for every joint.  Rows 0-3 hold the right arm with hand rule A (target = reference), rows
4-7 with rule B (target = reference + holding torque / kp), rows 8-11 are the stand policy alone (the arm at home).
One request: on from 1 s to 5 s (a 4 s hold), off until 8 s.  Measured over the last second of the hold:
  * the steady angle and the sag below horizontal (rule A should sag about 21 deg, rule B reach horizontal);
  * the hold action, the right shoulder's copper watts as the plant books them, against the prediction
    R (holding torque / k)^2 from gravity and the plant's own motor constants (no mechanical work in a still hold);
  * the settling time; the fastest the reference and the slewed PD target move (the firmware's arm limit 6 rad/s);
  * the arm's height energy, the whole body's centre-of-mass shift, falls;
  * the start network's input spreads for the twelve right-arm inputs against their spread over a rule-B raise:
    the widened spreads (D3) go to steps/A1_spreads.json when the network's are smaller.

What the stand network sees of the right arm (--see):
  home     its twelve right-arm inputs held at the normaliser's mean (the network sees an arm at rest): the
           physics answer -> answer.json and the spreads file
  raw      the inputs as they are, the start checkpoint unchanged: how the start network reacts to a raised arm
  widened  the normaliser's spreads widened from steps/A1_spreads.json (D3): what training would start from
-> outputs/steps/A1/answer[_raw|_widened].json and a printed table; the first fall time of every robot.

chain (S1): one robot, float64, quiet, the warm-started network (mbrl/grad/warm.py) for 21 joints and rule B for the
right shoulder pitch.  The request comes on inside a window of K = 20 control steps; the window's actions are recorded
and replayed as fixed numbers (the learner differentiates with respect to the actions).  One action, the right
shoulder pitch's at control step k0 inside the raise, is nudged by +-eps.  Recorded at every 1 ms plant step for that
joint: the PD target the driver receives (after the delay), the coil volts, the coil flux, the current, the motor
torque, the joint's momentum and its angle.  Compared:
  * autograd (one graph over the window) against the central difference, link by link at every control step's end
    from k0 on: relative error <= 1e-6 where the derivative is not zero;
  * d(objective)/d(action) three ways: the learner's own window() (the co-state carried back one control step at a
    time), one graph, the central difference (1 robot: window()'s gradient cut is a factor of exactly 1);
  * the exact zeros the chain predicts: (1) nothing of the nudge reaches the motor before the delay has passed (20 ms:
    the angle at the end of step k0 does not move); (2) a step whose target the 6 rad/s slew limit holds: its action
    moves no target, its derivative is the action_rate term alone; (3) the window's last actions whose targets the
    motor never receives inside the window (1 with 20 ms, up to 3 with 70 ms): again the action_rate term alone;
  * the sign test: the arm's cost (arm_track over the window) has the sign the chain predicts and is far larger for
    the right shoulder action than for a left hip pitch action;
  * the same derivatives at float32 (the precision of a GPU run).
Run twice: a fixed 20 ms delay, then random 10-70 ms delays redrawn between steps (as in training).
-> outputs/steps/A1/chain.json, chain.png.

window (S3): the learner's own window (train.window, K = 20) from the warm-started network at update 0, 16 quiet
robots, the request switching on at step 5.  Run twice from the same state: with the request, and without it.  The
difference is what the request alone does to d(objective)/d(action), per control step: for the right shoulder pitch,
and for the four ankle actions (the balance answer to an arm that should move forward).  Also the co-state (the
derivative of everything later with respect to the state, carried back one control step at a time) of the right
shoulder's angle, momentum and coil flux.  Bar: the ankles' difference is not zero after the switch.
-> outputs/steps/A1/window.json, window.png.

openloop (S4): no network.  Robots holding the arm with rule A (about 21 deg low); the window's actions, all 22
joints, are free numbers optimised with Adam on the learner's window (probe_step.OpenLoop), from rule A's actions.
K = 5, 20, 50 control steps; once with the A1 cost and once with the old stand cost plus arm_track (alternative C1).
Reported: the right shoulder's action over the last half of the window against rule B's -2.21, the arm's angle,
and with the old cost how far short of horizontal it stops.
-> outputs/steps/A1/openloop.json, openloop.png.

weights (S6): which w_track (arm_track's weight) gives the raising robots gradients 1-3 times the batch median at the
start (Q4: the learner cuts every robot's gradient at 3 x the median, so a larger arm signal would be cut, a smaller
one drowns in standing).  16 robots on the differentiable plant in the training's world (sensor noise, pushes,
10-70 ms delays, the training request schedule), the warm-started network; 3 s of standing first, so the requests
are mixed; then 3 learner windows (train.window, K = 20, the learner's clip and action noise) for every weight, from
the same states (the forward pass does not depend on the weight).  Reported per weight: the median gradient of the
robots asked to raise and of the others, the batch median, their ratio, the cut share of each group.  The weight
chosen: the ratio inside 1-3, nearest 2.
-> outputs/steps/A1/weights.json.

bars: reads a stage's saved numbers and prints each bar with PASS or FAIL (steps/A1.sh check stops at a FAIL).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from mbrl import paths
from mbrl.grad.arm_env import RSP, GradArm
from mbrl.grad.env import POLICY_DT, SUBSTEPS
from mbrl.grad.warm import widen
from mbrl.mpc.nets import MLP
from ph_k1 import firmware as fwm
from ph_k1.dynamics import forward_kinematics, generalized_force, gravity_wrenches
from rl.arm import contract as AC
from rl.arm.task import ArmParams, arm_height_energy
from rl.stand import contract as SC

START = paths.REPO / "policies" / "grad-stand-v1c_80.pt"
OUT = paths.REPO / "outputs" / "steps" / "A1"
SPREADS = paths.REPO / "steps" / "A1_spreads.json"


def load_stand(path: Path, dtype, spreads: dict | None = None) -> MLP:
    """The stand network; `spreads` {column: spread} replaces those normaliser spreads (D3's widening)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = dict(ck["actor_state_dict"])
    if spreads:
        std, var = sd["obs_normalizer._std"].clone(), sd["obs_normalizer._var"].clone()
        for c, v in spreads.items():
            std[0, int(c)], var[0, int(c)] = float(v), float(v) ** 2
        sd["obs_normalizer._std"], sd["obs_normalizer._var"] = std, var
    net = MLP(SC.OBS_DIM, SC.NUM_ACTIONS)
    net.load_state_dict(sd)
    return net.to(dtype=dtype).eval()


def whole_com(model, q: torch.Tensor) -> torch.Tensor:
    kin = forward_kinematics(model, q)
    m = model.mass[None, :, None]
    return (m * kin.com).sum(1) / model.mass.sum()


def answer(args) -> dict:
    dt = torch.float64
    torch.manual_seed(0)
    params = replace(ArmParams(), score_first_s=1.0, score_on_s=4.0, score_off_s=3.0)
    groups = {"rule A": range(0, 4), "rule B": range(4, 8), "stand only": range(8, 12)}
    env = GradArm(12, seed=args.seed, schedule="score", params=params, dtype=dt)
    spreads = json.loads(SPREADS.read_text()) if args.see == "widened" else None
    stand = load_stand(args.start, dt, spreads)
    arm_cols = list(AC.RIGHT_ARM_OBS_COLUMNS)
    arm_mean = stand.obs_normalizer._mean[0, arm_cols].clone()
    task = env.task
    rows_rule = torch.full((12,), -1, dtype=torch.long)
    rows_rule[0:4], rows_rule[4:8] = 0, 1
    steps = int(round(args.seconds / POLICY_DT))
    rec = {k: [] for k in ("angle", "ref", "request", "target", "action", "copper_J", "supplied_J", "gearbox_J", "obs")}
    fell = torch.zeros(12, dtype=torch.bool)
    fall_t = torch.full((12,), float("nan"), dtype=dt)
    q_home = env.plant.q.clone()
    t0 = time.time()
    with torch.no_grad():
        for k in range(steps):
            env.between_steps()
            obs = env.observe()
            seen = obs[:, :SC.OBS_DIM].clone()
            if args.see == "home":
                seen[:, arm_cols] = arm_mean
            a = stand(seen)
            ref = env.mem["ref"]
            a_rsp = a[:, AC.RSP_ACTION].clone()
            for rule, i in (("A", 0), ("B", 1)):
                sel = rows_rule == i
                a_rsp = torch.where(sel, task.rule_action(ref, rule), a_rsp)
            a[:, AC.RSP_ACTION] = a_rsp
            _, info = env.step(a)
            new = env.fallen() & ~fell
            fall_t = torch.where(new, torch.tensor((k + 1) * POLICY_DT, dtype=dt), fall_t)
            fell |= new
            rec["angle"].append(info["rsp_angle"].clone())
            rec["ref"].append(info["ref"].clone())
            rec["request"].append(info["request"].clone())
            rec["target"].append(env.fw.last_target[:, RSP].clone())
            rec["action"].append(a[:, AC.RSP_ACTION].clone())
            rec["copper_J"].append(info["shoulder_copper_J"].clone())
            rec["supplied_J"].append(info["shoulder_supplied_J"].clone())
            rec["gearbox_J"].append(info["shoulder_gearbox_J"].clone())
            rec["obs"].append(obs[:, list(AC.RIGHT_ARM_OBS_COLUMNS)].clone())
            if k == int(round(4.5 / POLICY_DT)):       # mid-hold: the arm's height energy and the centre of mass
                q_hold = env.plant.q.clone()
    R = {k: torch.stack(v) for k, v in rec.items()}          # (steps, 12[, 12])
    t = (torch.arange(steps, dtype=dt) + 1) * POLICY_DT
    hold = (t > 4.0) & (t <= 5.0)                               # the last second of the 4 s hold
    on_start = int(torch.nonzero(R["request"][:, 0] > 0.5)[0])
    mot = env.plant.motors
    Rr, kr = float(mot.R[RSP]), float(mot.k[RSP])
    height_E = arm_height_energy(env.model, q_hold, q_home)
    com_shift = (whole_com(env.model, q_hold) - whole_com(env.model, q_home))[:, :2] * 1000.0     # mm, x y
    kin = forward_kinematics(env.model, q_hold)           # the holding torque at the robots' actual pose (trunk tilt,
    hold_actual = -generalized_force(kin, gravity_wrenches(env.model, kin))[:, 6 + RSP]   # the other arm joints)
    res = {"see": args.see, "seconds": args.seconds, "wall_s": round(time.time() - t0, 1), "start": str(args.start),
           "motor_R_ohm": Rr, "motor_k_Nm_per_A": kr, "kp": task.kp_rsp, "tau_s": params.tau_s, "groups": {}}
    for name, rows in groups.items():
        rows = list(rows)
        ang = R["angle"][hold][:, rows]
        steady = float(ang.mean())
        settle = None
        if name != "stand only":
            err = (R["angle"][:, rows] - steady).abs().max(-1).values         # worst robot
            ok = err <= math.radians(2.0)
            last = int(hold.nonzero()[-1])
            for s in range(on_start, last):
                if bool(ok[s:last + 1].all()):
                    settle = round(float((s - on_start) * POLICY_DT), 3)
                    break
        copper_w = float(R["copper_J"][hold][:, rows].mean() / POLICY_DT)
        tau_hold = float(task.holding_torque(torch.tensor([steady], dtype=dt)))
        g = {"steady_angle_deg": round(math.degrees(steady), 2),
             "below_horizontal_deg": round(math.degrees(steady + math.pi / 2), 2),
             "hold_action": round(float(R["action"][hold][:, rows].mean()), 3),
             "settle_s_within_2deg": settle,
             "shoulder_copper_W_booked": round(copper_w, 3),
             "shoulder_copper_W_predicted": round(Rr * (tau_hold / kr) ** 2, 3),
             "holding_torque_at_steady_Nm": round(tau_hold, 3),
             "holding_torque_actual_pose_Nm": round(float(hold_actual[rows].mean()), 3),
             "shoulder_copper_W_predicted_actual_pose": round(float((Rr * (hold_actual[rows] / kr) ** 2).mean()), 3),
             "shoulder_supplied_W": round(float(R["supplied_J"][hold][:, rows].mean() / POLICY_DT), 3),
             "shoulder_gearbox_W": round(float(R["gearbox_J"][hold][:, rows].mean() / POLICY_DT), 4),
             "peak_target_speed_rad_s": round(float((R["target"][:, rows].diff(dim=0).abs().max()) / POLICY_DT), 2),
             "arm_height_energy_J": round(float(height_E[rows].mean()), 3),
             "com_shift_mm_xy": [round(float(x), 1) for x in com_shift[rows].mean(0)],
             "falls": int(fell[rows].sum()),
             "fall_times_s": [None if math.isnan(x) else round(x, 2) for x in fall_t[rows].tolist()]}
        res["groups"][name] = g
    res["peak_reference_speed_rad_s"] = round(float(R["ref"][:, 0].diff().abs().max() / POLICY_DT), 2)
    # the start network's spreads of the 12 right-arm inputs against their spread over a rule-B raise
    ck = torch.load(args.start, map_location="cpu", weights_only=False)
    std = ck["actor_state_dict"]["obs_normalizer._std"][0]
    raise_std = R["obs"][:, 4:8].reshape(-1, len(AC.RIGHT_ARM_OBS_COLUMNS)).std(0)
    cols = {}
    for j, c in enumerate(AC.RIGHT_ARM_OBS_COLUMNS):
        cols[c] = {"network": round(float(std[c]), 5), "rule_B_raise": round(float(raise_std[j]), 5)}
    res["arm_input_spreads"] = cols
    widen = {c: max(v["network"], v["rule_B_raise"]) for c, v in cols.items() if v["network"] < v["rule_B_raise"]}
    res["widened_columns"] = sorted(widen)
    if widen and args.see == "home" and not bool(fell[4:8].any()):    # only a clean rule-B raise sets the spreads
        SPREADS.parent.mkdir(parents=True, exist_ok=True)
        SPREADS.write_text(json.dumps({str(c): round(v, 5) for c, v in sorted(widen.items())}, indent=1) + "\n")
        res["spreads_written"] = str(SPREADS)
    OUT.mkdir(parents=True, exist_ok=True)
    res["file"] = str(OUT / ("answer.json" if args.see == "home" else f"answer_{args.see}.json"))
    Path(res["file"]).write_text(json.dumps(res, indent=1) + "\n")
    return res


# ----------------------------------------------------------------------------- S1: the chain
LINKS = ("target_sent", "volts", "flux", "current", "torque", "momentum", "angle")
UNITS = {"target_sent": "rad", "volts": "V", "flux": "Wb", "current": "A", "torque": "N.m", "momentum": "N.m.s",
         "angle": "rad"}
RSP_NAME = AC.JOINT_NAMES[RSP]
LHP_NAME = "Left_Hip_Pitch"
LHP_ACTION = AC.SIM2REAL[AC.JOINT_NAMES.index(LHP_NAME)]


class _Recorder:
    """The right shoulder pitch's chain at every 1 ms plant step, graph kept: wraps the motor driver and the plant."""

    def __init__(self, env):
        self.env, self.rec = env, {k: [] for k in LINKS}

    def __enter__(self):
        env, rec = self.env, self.rec
        self._volts, step0 = fwm.motor_volts, env.plant.step

        def volts(plant, target, kp, kd, qd=None):
            rec["target_sent"].append(target[:, RSP])
            v = self._volts(plant, target, kp, kd, qd)
            rec["volts"].append(v[:, RSP])
            return v

        def step(volts=None, **kw):
            info = step0(volts, **kw)
            pl = env.plant
            rec["flux"].append(pl.lam[:, RSP])
            rec["current"].append(info.current[:, RSP])
            rec["torque"].append(info.torque[:, RSP])
            rec["momentum"].append(pl.p[:, 6 + RSP])
            rec["angle"].append(pl.q[:, 7 + RSP])
            return info

        fwm.motor_volts, env.plant.step = volts, step
        return self

    def __exit__(self, *exc):
        fwm.motor_volts = self._volts
        del self.env.plant.step                   # the class's own step again

    def stacked(self) -> dict:
        return {k: torch.stack(v)[:, 0] for k, v in self.rec.items()}     # (K * 20,) per link


def _clone(state: dict, dtype=None) -> dict:
    return {k: (v.clone() if dtype is None or not v.is_floating_point() else v.to(dtype).clone()) for k, v in state.items()}


def _roll(env, start, gen_state, A, gamma, record=False):
    """The window again from `start` with the actions A (K,1,22): -> objective (the learner's: discounted reward minus
    term 2 at the end), the chain records, the reference, the delays, the target after the safety filter, per step."""
    env.set_state(_clone(start))
    env.gen.set_state(gen_state)
    obj, disc = 0.0, 1.0
    refs, lags, targets = [], [], []
    with (_Recorder(env) if record else nullcontext()) as rc:
        for t in range(A.shape[0]):
            env.between_steps()
            refs.append(env.mem["ref"][0].detach().clone())
            lags.append(int(env.fw.lag[0]))
            r, _ = env.step(A[t])
            targets.append(env.fw.last_target[0, RSP])
            obj = obj + disc * r.mean()
            if bool(env.fallen().any()):
                raise RuntimeError("the robot fell inside the chain window")
            disc *= gamma
        obj = obj - disc * env.terminal_cost(1.0, 1.0).mean()
    return obj, (rc.stacked() if record else None), torch.stack(refs), lags, torch.stack(targets)


def _learner_gradient(env, start, gen_state, A, s0, gamma):
    """d(objective)/d(action) from the learner's own window(): replay A whatever the network would say."""
    from mbrl.grad.train import window
    env.set_state(_clone(start))
    env.gen.set_state(gen_state)

    def replay(obs):
        # open loop: the recorded action whatever the observation says.  0 x observation keeps the action on the path
        # from the cost back to the state, where window() reads d(objective)/d(action) with a hook (exact zeros added)
        j = int(round(float(env.mem["t"][0]) / POLICY_DT)) - 1 - s0
        return A[j].detach() + 0.0 * obs.sum(-1, keepdim=True)

    args = SimpleNamespace(steps=A.shape[0], action_noise=0.0, clip=3.0, gamma=gamma, terminal_seconds=1.0,
                           terminal_kinetic=1.0, fall_weight=1.0)
    return window(env, replay, args)["g"][:, 0]                       # (K, 22)


def _rate_only(A, a_prev, k, i, w_rate, gamma):
    """d(objective)/d(a_k[i]) if a_k moved nothing but the action_rate term (weight w_rate per (rad)^2 per second)."""
    K = A.shape[0]
    prev = a_prev[0, i] if k == 0 else A[k - 1, 0, i]
    g = gamma ** k * w_rate * POLICY_DT * 2 * (A[k, 0, i] - prev)
    if k + 1 < K:
        g = g - gamma ** (k + 1) * w_rate * POLICY_DT * 2 * (A[k + 1, 0, i] - A[k, 0, i])
    return float(g)


def _rel(a: float, b: float) -> float:
    m = max(abs(a), abs(b))
    return 0.0 if m == 0.0 else abs(a - b) / m


def _chain_env(args, delay_ms, dtype):
    params = replace(ArmParams(), score_first_s=args.request_s, score_on_s=3.0, score_off_s=3.0)
    return GradArm(1, seed=args.seed, schedule="score", params=params, dtype=dtype, delay_ms=delay_ms)


def _replay_lags(env, lags: list, s0: int) -> None:
    """Every replay of the window gets the delays the recording had.  The firmware draws new delays from torch's
    global random generator (ph_k1.firmware.draw_lags without a generator), not from the env's own, so replays that
    differ in anything that draws (the learner's action noise) would otherwise get other delays."""
    def redraw(hold_prob: float = 0.3) -> None:          # called first in between_steps, before the time moves on
        j = int(round(float(env.mem["t"][0]) / POLICY_DT)) - s0
        if 0 <= j < len(lags):
            env.fw.lag = torch.tensor([lags[j]], dtype=torch.long, device=env.device)
    env.redraw_lags = redraw


def _chain_run(args, delay_ms) -> dict:
    dt, K, gamma = torch.float64, args.steps, 0.99
    torch.manual_seed(args.seed)        # the firmware draws delays from torch's global generator: seed it, then the env
    env = _chain_env(args, delay_ms, dt)
    task = env.task
    net = widen(args.start, 1, json.loads(SPREADS.read_text())).to(dt)

    def act(obs):
        a = net(obs)
        a[:, AC.RSP_ACTION] = task.rule_action(env.mem["ref"], "B")
        return a

    s0 = int(round(args.window_s / POLICY_DT))
    with torch.no_grad():
        for _ in range(s0):
            env.between_steps()
            env.step(act(env.observe()))
        start, gen_state = _clone(env.get_state()), env.gen.get_state()
        A, drawn = [], []
        for _ in range(K):
            env.between_steps()
            drawn.append(int(env.fw.lag[0]))
            a = act(env.observe())
            A.append(a.clone())
            env.step(a)
        A = torch.stack(A)                                                  # (K, 1, 22)
        _replay_lags(env, drawn, s0)
        _, base, refs, lags, targets = _roll(env, start, gen_state, A, gamma, record=True)
    # where the raise starts, which steps the slew limit holds, the nudged step k0
    on = [float(env.task.update_request({"t": torch.tensor([(s0 + j) * POLICY_DT], dtype=dt)}, POLICY_DT, None,
                                        "score")["request"][0]) for j in range(K)]
    raise_at = on.index(1.0)
    d_slew = fwm.MAX_TARGET_VELOCITY[RSP] * POLICY_DT
    prev_t = torch.cat((start["last_target"][0, RSP:RSP + 1], targets[:-1]))
    decoded = env.contract.default_qpos[RSP] + env.contract.action_scale[RSP] * A[:, 0, AC.RSP_ACTION]
    slewed = [j for j in range(K) if abs(abs(float(targets[j] - prev_t[j])) - d_slew) < 1e-12
              and abs(float(decoded[j] - targets[j])) > 1e-9]
    k0 = next(j for j in range(raise_at + 2, K) if j not in slewed and abs(float(decoded[j] - targets[j])) < 1e-12)
    w_rate = task.weights["action_rate"]

    # central differences D(eps): the nudged action, the slewed step and the one before it, the trailing actions.
    # Their own noise is measured as |D(eps) - D(eps/2)|: rounding in the plant (about 1e-8 V per unit action in the
    # coil volts) is larger than the eps^2 error, so a Richardson combination made every point worse (tried, 3 Dec)
    def central(k, i, eps):
        out = []
        for sgn in (1.0, -1.0):
            Ap = A.clone()
            Ap[k, 0, i] += sgn * eps
            with torch.no_grad():
                obj, rec, _, _, tg = _roll(env, start, gen_state, Ap, gamma, record=True)
            out.append((obj.double(), {k_: v.double() for k_, v in rec.items()}, tg.double()))
        (o1, r1, t1), (o2, r2, t2) = out
        return (o1 - o2) / (2 * eps), {k_: (r1[k_] - r2[k_]) / (2 * eps) for k_ in LINKS}, (t1 - t2) / (2 * eps)

    def fd(k, i):
        (oa, la, ta), (ob, lb, _) = central(k, i, args.eps), central(k, i, args.eps / 2)
        return float(oa), la, ta, {k_: (la[k_] - lb[k_]).abs() for k_ in LINKS}, abs(float(oa - ob))

    t0 = time.time()
    fd_obj_k0, fd_links, fd_targets, fd_noise, fd_obj_noise = fd(k0, AC.RSP_ACTION)
    # (3) the trailing actions: the last control step whose target the motor receives inside the window
    read = [((m * SUBSTEPS + s - lags[m]) // SUBSTEPS) for m in range(K) for s in range(SUBSTEPS)]
    trailing = list(range(max(read) + 1, K))
    fd_trail = {k: fd(k, AC.RSP_ACTION)[0] for k in trailing}
    fd_slew = {}
    for k in slewed[:1]:
        o_own, _, tg_own, _, _ = fd(k, AC.RSP_ACTION)
        tg_before = fd(k - 1, AC.RSP_ACTION)[2]
        fd_slew = {"k": k, "obj": o_own, "target_own": float(tg_own[k]), "target_from_before": float(tg_before[k])}
    t_fd = time.time() - t0

    # autograd, one graph over the window
    t0 = time.time()
    leaf = A.clone().requires_grad_(True)
    obj, rec, refs_g, _, targets_g = _roll(env, start, gen_state, leaf, gamma, record=True)
    g_one = torch.autograd.grad(obj, leaf, retain_graph=True)[0][:, 0]                  # (K, 22)
    steps_sel = sorted({j for j in (k0, k0 + 1, k0 + 2, k0 + 3, k0 + 5, k0 + 8, K - 1) if k0 <= j < K})
    ag_links = {}
    for link in LINKS:
        ag_links[link] = {}
        for j in steps_sel:
            n = j * SUBSTEPS + SUBSTEPS - 1                                              # the step's last 1 ms
            ag_links[link][j] = float(torch.autograd.grad(rec[link][n], leaf, retain_graph=True)[0][k0, 0, AC.RSP_ACTION])
    arm_cost = (-task.weights["arm_track"] * POLICY_DT
                * (torch.stack([rec["angle"][j * SUBSTEPS + SUBSTEPS - 1] for j in range(K)]) - refs_g).square()).sum()
    g_arm = torch.autograd.grad(arm_cost, leaf, retain_graph=True)[0][k0, 0]
    slew_ag = {}
    if slewed:
        k = slewed[0]
        gt = torch.autograd.grad(targets_g[k], leaf, retain_graph=True)[0][:, 0, AC.RSP_ACTION]
        slew_ag = {"target_own": float(gt[k]), "target_from_before": float(gt[k - 1])}
    t_ag = time.time() - t0
    del obj, rec, leaf

    t0 = time.time()
    g_learner = _learner_gradient(env, start, gen_state, A, s0, gamma)
    t_learner = time.time() - t0

    # ---- the comparisons
    links = {}
    for link in LINKS:
        peak = float(fd_links[link].abs().max())
        rows = []
        for j in steps_sel:
            n = j * SUBSTEPS + SUBSTEPS - 1
            a_, f_, nz = ag_links[link][j], float(fd_links[link][n]), float(fd_noise[link][n])
            counted = max(abs(a_), abs(f_)) >= 1e-6 * peak
            rel = _rel(a_, f_) if counted else None
            rows.append({"step": j, "ms_after_action": (j - k0 + 1) * SUBSTEPS, "autograd": a_, "central_difference": f_,
                         "fd_noise": nz, "rel_error": rel,
                         "ok": rel is None or rel <= 1e-6 or abs(a_ - f_) <= nz,
                         "decided_by_fd_noise": rel is not None and rel > 1e-6 and abs(a_ - f_) <= nz})
        links[link] = {"unit_per_action": UNITS[link], "peak": peak, "rows": rows,
                       "max_rel_error": max([r["rel_error"] for r in rows if r["rel_error"] is not None], default=0.0),
                       "all_ok": all(r["ok"] for r in rows),
                       "steps_decided_by_fd_noise": [r["step"] for r in rows if r["decided_by_fd_noise"]]}
    first_reach = next((n for n in range(k0 * SUBSTEPS, K * SUBSTEPS) if float(fd_links["target_sent"][n]) != 0.0), None)
    zeros = {"delay": {"lag_ms_at_k0": lags[k0], "ms_until_the_motor_sees_it": None if first_reach is None
                       else first_reach - k0 * SUBSTEPS,
                       "links_zero_through_step_k0": {l_: bool((fd_links[l_][k0 * SUBSTEPS:(k0 + 1) * SUBSTEPS] == 0).all())
                                                      for l_ in LINKS} if lags[k0] >= SUBSTEPS else None,
                       "angle_end_of_k0_autograd": ag_links["angle"][k0]}}
    a_prev = start["actions"]
    if slewed:
        k = slewed[0]
        pred = _rate_only(A, a_prev, k, AC.RSP_ACTION, w_rate, gamma)
        zeros["slew"] = {"steps_held_by_slew": slewed, "k": k, **{f"autograd_{n_}": v for n_, v in slew_ag.items()},
                         **{f"central_difference_{n_}": fd_slew[n_] for n_ in ("target_own", "target_from_before")},
                         "action_scale": float(env.contract.action_scale[RSP]),
                         "objective_rate_only": pred, "objective_learner": float(g_learner[k, AC.RSP_ACTION]),
                         "objective_one_graph": float(g_one[k, AC.RSP_ACTION]), "objective_central_difference": fd_slew["obj"],
                         "rel_learner_vs_rate_only": _rel(float(g_learner[k, AC.RSP_ACTION]), pred)}
    zeros["trailing"] = {"last_step_read_inside_window": max(read), "lags_ms_last_steps": lags[-4:], "rows": [
        {"k": k, "rate_only": _rate_only(A, a_prev, k, AC.RSP_ACTION, w_rate, gamma),
         "learner": float(g_learner[k, AC.RSP_ACTION]), "one_graph": float(g_one[k, AC.RSP_ACTION]),
         "central_difference": fd_trail[k],
         "rel_learner_vs_rate_only": _rel(float(g_learner[k, AC.RSP_ACTION]), _rate_only(A, a_prev, k, AC.RSP_ACTION, w_rate, gamma))}
        for k in trailing]}
    lag_after = base["angle"][(k0 + 1) * SUBSTEPS + SUBSTEPS - 1::SUBSTEPS] - refs[k0 + 1:]   # ends of steps k0+1..
    objective = {"k0": k0, "learner": float(g_learner[k0, AC.RSP_ACTION]), "one_graph": float(g_one[k0, AC.RSP_ACTION]),
                 "central_difference": fd_obj_k0, "fd_noise": fd_obj_noise,
                 "rel_learner_vs_one_graph_all_entries": float((g_learner - g_one).abs().max() / g_one.abs().max()),
                 "rel_one_graph_vs_central_difference": _rel(float(g_one[k0, AC.RSP_ACTION]), fd_obj_k0)}
    sign = {"angle_minus_reference_after_k0_mean_deg": float(torch.rad2deg(lag_after).mean()),
            "d_arm_cost_d_right_shoulder_action": float(g_arm[AC.RSP_ACTION]),
            "d_arm_cost_d_left_hip_pitch_action": float(g_arm[LHP_ACTION]),
            "ratio": float(g_arm[AC.RSP_ACTION].abs() / g_arm[LHP_ACTION].abs().clamp_min(1e-300))}
    sign["expected_sign"] = 1.0 if sign["angle_minus_reference_after_k0_mean_deg"] > 0 else -1.0
    sign["sign_ok"] = math.copysign(1.0, sign["d_arm_cost_d_right_shoulder_action"]) == sign["expected_sign"]
    return {"delay_ms": list(delay_ms), "lags_ms": drawn, "window_start_s": s0 * POLICY_DT, "raise_starts_at_step": raise_at,
            "k0": k0, "eps": args.eps, "fd": "central D(eps); noise |D(eps) - D(eps/2)|", "seconds": {"central_differences": round(t_fd, 1), "autograd": round(t_ag, 1),
                                                   "learner_window": round(t_learner, 1)},
            "links": links, "objective": objective, "zeros": zeros, "sign": sign,
            "curves": {"ms": list(range(1, (K - k0) * SUBSTEPS + 1)),
                       **{l_: fd_links[l_][k0 * SUBSTEPS:].tolist() for l_ in LINKS}},
            "g_learner_rsp": g_learner[:, AC.RSP_ACTION].tolist(), "g_one_graph_rsp": g_one[:, AC.RSP_ACTION].tolist(),
            "_replay": (start, gen_state, A, k0, steps_sel)}


def _float32(args, run64) -> dict:
    """The one-graph derivatives again at float32 from the same state and actions: how far they move."""
    start, gen_state, A, k0, steps_sel = run64["_replay"]
    env = _chain_env(args, tuple(run64["delay_ms"]), torch.float32)
    _replay_lags(env, run64["lags_ms"], int(round(run64["window_start_s"] / POLICY_DT)))
    leaf = A.to(torch.float32).clone().requires_grad_(True)
    obj, rec, _, _, _ = _roll(env, _clone(start, torch.float32), gen_state, leaf, 0.99, record=True)
    g = torch.autograd.grad(obj, leaf, retain_graph=True)[0][k0, 0, AC.RSP_ACTION]
    out = {"objective": {"float32": float(g), "float64": run64["objective"]["one_graph"],
                         "rel": _rel(float(g), run64["objective"]["one_graph"])}, "links": {}}
    for link in ("target_sent", "current", "torque", "angle"):
        j = steps_sel[min(3, len(steps_sel) - 1)]
        a32 = float(torch.autograd.grad(rec[link][j * SUBSTEPS + SUBSTEPS - 1], leaf, retain_graph=True)[0][k0, 0, AC.RSP_ACTION])
        a64 = next(r["autograd"] for r in run64["links"][link]["rows"] if r["step"] == j)
        out["links"][link] = {"step": j, "float32": a32, "float64": a64, "rel": _rel(a32, a64)}
    return out


def chain(args) -> dict:
    if not SPREADS.exists():
        raise SystemExit(f"{SPREADS} is missing: run `answer --see home` (S0) first")
    t0 = time.time()
    res = {"joint": RSP_NAME, "compared_with": LHP_NAME, "bar_rel": 1e-6, "runs": {}}
    for name, delay in (("fixed_20ms", (20.0, 20.0)), ("random_10_70ms", (10.0, 70.0))):
        res["runs"][name] = _chain_run(args, delay)
    res["float32"] = _float32(args, res["runs"]["fixed_20ms"])
    for r in res["runs"].values():
        r.pop("_replay")
    res["wall_s"] = round(time.time() - t0, 1)
    res["pass"] = _chain_verdict(res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "chain.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def _chain_verdict(res) -> dict:
    v = {}
    for name, r in res["runs"].items():
        z = r["zeros"]
        o = r["objective"]
        checks = {"links <= 1e-6 or within the difference's own noise": all(l_["all_ok"] for l_ in r["links"].values()),
                  "objective one graph vs central difference <= 1e-6": o["rel_one_graph_vs_central_difference"] <= res["bar_rel"]
                  or abs(o["one_graph"] - o["central_difference"]) <= o["fd_noise"],
                  "learner vs one graph <= 1e-9": r["objective"]["rel_learner_vs_one_graph_all_entries"] <= 1e-9,
                  "trailing actions: action_rate alone": all(t["rel_learner_vs_rate_only"] <= 1e-9 for t in z["trailing"]["rows"]),
                  "sign": r["sign"]["sign_ok"], "right shoulder >= 10x left hip": r["sign"]["ratio"] >= 10.0}
        if z["delay"]["links_zero_through_step_k0"] is not None:
            checks["delay: nothing moves before 20 ms"] = all(z["delay"]["links_zero_through_step_k0"].values()) and \
                z["delay"]["angle_end_of_k0_autograd"] == 0.0
        if "slew" in z:
            checks["slew: own target exactly 0"] = z["slew"]["autograd_target_own"] == 0.0 and z["slew"]["central_difference_target_own"] == 0.0
            checks["slew: action_rate alone"] = z["slew"]["rel_learner_vs_rate_only"] <= 1e-9
        v[name] = checks
    return v


def _print_chain(res):
    print(f"S1 chain: {res['joint']} (wall {res['wall_s']} s)")
    for name, r in res["runs"].items():
        print(f"\n== {name}: window from {r['window_start_s']:.2f} s, raise starts at step {r['raise_starts_at_step']}, "
              f"nudged step k0 = {r['k0']}, eps = {r['eps']}, lag at k0 = {r['zeros']['delay']['lag_ms_at_k0']} ms")
        print(f"   {'link':12s} {'step':>4s} {'ms':>4s} {'autograd':>14s} {'central diff':>14s} {'rel':>9s} {'diff noise':>10s}")
        for link, L in r["links"].items():
            for row in L["rows"]:
                rel = "   (zero)" if row["rel_error"] is None else f"{row['rel_error']:9.1e}"
                flag = "  <- within the difference's noise" if row["decided_by_fd_noise"] else ""
                print(f"   {link:12s} {row['step']:4d} {row['ms_after_action']:4d} {row['autograd']:14.6e} "
                      f"{row['central_difference']:14.6e} {rel} {row['fd_noise']:10.1e}  {L['unit_per_action']}/action{flag}")
        o = r["objective"]
        print(f"   d(objective)/d(action) at k0: learner {o['learner']:.9e}  one graph {o['one_graph']:.9e}  "
              f"central {o['central_difference']:.9e}  (learner vs one graph, all 20x22: {o['rel_learner_vs_one_graph_all_entries']:.1e})")
        z = r["zeros"]
        print(f"   delay: the motor first sees the nudge {z['delay']['ms_until_the_motor_sees_it']} ms after the action; "
              f"zero through step k0: {z['delay']['links_zero_through_step_k0']}")
        if "slew" in z:
            s = z["slew"]
            print(f"   slew holds steps {s['steps_held_by_slew']}: step {s['k']} own target autograd {s['autograd_target_own']} "
                  f"central {s['central_difference_target_own']}; from the action before {s['autograd_target_from_before']:.6f} "
                  f"(scale {s['action_scale']:.6f}); objective learner {s['objective_learner']:.6e} = action_rate alone {s['objective_rate_only']:.6e}")
        print(f"   trailing actions the motor never receives in the window: {[t['k'] for t in z['trailing']['rows']]} "
              f"(last step read {z['trailing']['last_step_read_inside_window']}, last lags {z['trailing']['lags_ms_last_steps']} ms)")
        for t in z["trailing"]["rows"]:
            print(f"   trailing step {t['k']}: learner {t['learner']:.6e}  action_rate alone {t['rate_only']:.6e}  "
                  f"central {t['central_difference']:.6e}")
        sg = r["sign"]
        print(f"   sign: arm {sg['angle_minus_reference_after_k0_mean_deg']:+.2f} deg from the reference -> expected "
              f"{'+' if sg['expected_sign'] > 0 else '-'}; d(arm cost)/d({res['joint']}) {sg['d_arm_cost_d_right_shoulder_action']:+.3e}, "
              f"d/d({res['compared_with']}) {sg['d_arm_cost_d_left_hip_pitch_action']:+.3e}, ratio {sg['ratio']:.0f}")
        print(f"   seconds: {r['seconds']}")
    f = res["float32"]
    print(f"\nfloat32 vs float64: objective {f['objective']['rel']:.1e}; " +
          ", ".join(f"{k} {v['rel']:.1e}" for k, v in f["links"].items()))
    for name, checks in res["pass"].items():
        print(f"{name}: " + "; ".join(f"{k}: {'PASS' if ok else 'FAIL'}" for k, ok in checks.items()))


# ----------------------------------------------------------------------------- S3: one window, step by step
ANKLES = ("Left_Ankle_Pitch", "Right_Ankle_Pitch", "Left_Ankle_Roll", "Right_Ankle_Roll")
ANKLE_ACTIONS = tuple(AC.SIM2REAL[AC.JOINT_NAMES.index(n)] for n in ANKLES)


def _window_once(args, request: bool) -> dict:
    from mbrl.grad.train import window
    dt, K = torch.float64, args.steps
    s0 = int(round(args.settle_s / POLICY_DT))
    first = (s0 + args.switch + 1) * POLICY_DT if request else 1e6     # on from window step `switch`
    params = replace(ArmParams(), score_first_s=first, score_on_s=1e3, score_off_s=1.0)
    torch.manual_seed(args.seed)
    env = GradArm(args.robots, seed=args.seed, schedule="score", params=params, dtype=dt)
    net = widen(args.start, 1, json.loads(SPREADS.read_text())).to(dt)
    with torch.no_grad():
        for _ in range(s0):
            env.between_steps()
            env.step(net(env.observe()))
    lam_rsp = {}

    def keep(t, lam):
        lam_rsp[t] = {"angle": lam["q"][:, 7 + RSP].detach().abs().median().item(),
                      "momentum": lam["p"][:, 6 + RSP].detach().abs().median().item(),
                      "flux": lam["lam"][:, RSP].detach().abs().median().item(),
                      "flux_max_all_joints": lam["lam"].detach().abs().max().item()}

    wargs = SimpleNamespace(steps=K, clip=3.0, action_noise=0.0, gamma=0.99, terminal_seconds=1.0,
                            terminal_kinetic=1.0, fall_weight=1.0)
    refs = []
    orig = env.between_steps

    def between():                       # keep the reference each step sees (forward pass only: K calls)
        orig()
        if len(refs) < K:
            refs.append(float(env.mem["ref"].mean()))
    env.between_steps = between
    start, gen = _clone(env.get_state()), env.gen.get_state()
    out = window(env, net, wargs, on_costate=keep)
    g = out["g"].detach()                                                       # (K, B, 22)
    # the same actions again, open loop: d(objective)/d(action) without the network's later reactions
    from mbrl.grad.probe_step import OpenLoop
    env.set_state(_clone(start))
    env.gen.set_state(gen)
    g_open = window(env, OpenLoop(out["act"].detach()), wargs)["g"].detach()
    return {"g": g, "g_open": g_open, "costate": [lam_rsp[t] for t in range(K + 1)],
            "ref_deg": [math.degrees(r) for r in refs],
            "clipped": out["stats"]["clipped"], "fell": out["stats"]["fell"], "objective": out["stats"]["objective"]}


def _end_angle_response(args) -> list:
    """d(right shoulder angle at the window's end)/d(its action at step k), one standing robot, open loop: why the
    first steps' derivatives point the other way (the PD spring's rebound after about 300 ms)."""
    dt, K = torch.float64, args.steps
    torch.manual_seed(args.seed)
    params = replace(ArmParams(), score_first_s=1e6, score_on_s=1.0, score_off_s=1.0)
    env = GradArm(1, seed=args.seed, schedule="score", params=params, dtype=dt)
    net = widen(args.start, 1, json.loads(SPREADS.read_text())).to(dt)
    with torch.no_grad():
        for _ in range(int(round(args.settle_s / POLICY_DT))):
            env.between_steps()
            env.step(net(env.observe()))
        start, gen = _clone(env.get_state()), env.gen.get_state()
        acts = []
        for _ in range(K):
            env.between_steps()
            a = net(env.observe())
            acts.append(a.clone())
            env.step(a)
    leaf = torch.stack(acts).clone().requires_grad_(True)
    env.set_state(_clone(start))
    env.gen.set_state(gen)
    for k in range(K):
        env.between_steps()
        env.step(leaf[k])
    g = torch.autograd.grad(env.plant.q[0, 7 + RSP], leaf)[0][:, 0, AC.RSP_ACTION]
    return [float(x) for x in g]


def window_check(args) -> dict:
    t0 = time.time()
    on, off = _window_once(args, True), _window_once(args, False)
    end_resp = _end_angle_response(args)
    d = on["g"] - off["g"]                                                      # what the request alone does
    d_open = on["g_open"] - off["g_open"]
    rows = []
    for k in range(args.steps):
        rows.append({"step": k, "request": int(k >= args.switch), "ref_deg": round(on["ref_deg"][k], 2),
                     "d_shoulder_with": float(on["g"][k, :, AC.RSP_ACTION].mean()),
                     "d_shoulder_without": float(off["g"][k, :, AC.RSP_ACTION].mean()),
                     "d_shoulder_from_request": float(d[k, :, AC.RSP_ACTION].mean()),
                     "d_shoulder_from_request_open_loop": float(d_open[k, :, AC.RSP_ACTION].mean()),
                     **{f"d_{n}_from_request": float(d[k, :, i].mean()) for n, i in zip(ANKLES, ANKLE_ACTIONS)},
                     "ankles_from_request_abs": float(d[k][:, list(ANKLE_ACTIONS)].abs().mean()),
                     "d_end_angle_d_shoulder": end_resp[k],
                     **{f"costate_{q}": on["costate"][k][q] for q in ("angle", "momentum", "flux")}})
    after = [r["ankles_from_request_abs"] for r in rows if r["request"]]
    res = {"joint": RSP_NAME, "robots": args.robots, "steps": args.steps, "switch_step": args.switch,
           "rows": rows, "costate_end": on["costate"][args.steps],
           "flux_costate_max_any_joint_any_step": max(c["flux_max_all_joints"] for c in on["costate"]),
           "clipped_share": {"with": on["clipped"], "without": off["clipped"]},
           "fell": {"with": on["fell"], "without": off["fell"]},
           "ankles_after_switch_mean_abs": sum(after) / len(after),
           "shoulder_after_switch_mean": sum(r["d_shoulder_from_request"] for r in rows if r["request"]) / len(after),
           "before_switch_shoulder_mean": sum(r["d_shoulder_from_request"] for r in rows if not r["request"]) / args.switch,
           "wall_s": round(time.time() - t0, 1)}
    res["pass"] = {"ankles move after the switch": res["ankles_after_switch_mean_abs"] > 1e-9}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "window.json").write_text(json.dumps(res, indent=1) + "\n")
    window_figure(res, OUT / "window.png")
    return res


def _print_window(res):
    print(f"S3 window: {res['robots']} robots, K = {res['steps']}, the request switches on at step {res['switch_step']}"
          f" (wall {res['wall_s']} s); gradient cut share with/without {res['clipped_share']}")
    print(f"   {'step':>4s} {'req':>3s} {'ref deg':>8s} {'d shoulder':>12s} {'(without)':>12s} {'from request':>13s} "
          f"{'open loop':>11s} {'L ankle p':>11s} {'R ankle p':>11s} {'|ankles|':>10s} | co-state shoulder: {'angle':>9s} {'momentum':>9s} {'flux':>9s}")
    for r in res["rows"]:
        print(f"   {r['step']:4d} {r['request']:3d} {r['ref_deg']:8.2f} {r['d_shoulder_with']:12.3e} {r['d_shoulder_without']:12.3e} "
              f"{r['d_shoulder_from_request']:13.3e} {r['d_shoulder_from_request_open_loop']:11.3e} {r['d_Left_Ankle_Pitch_from_request']:11.3e} "
              f"{r['d_Right_Ankle_Pitch_from_request']:11.3e} {r['ankles_from_request_abs']:10.3e} | "
              f"{'':19s}{r['costate_angle']:9.2e} {r['costate_momentum']:9.2e} {r['costate_flux']:9.2e}")
    print(f"   after the switch: shoulder {res['shoulder_after_switch_mean']:+.3e}, ankles |{res['ankles_after_switch_mean_abs']:.3e}|;"
          f" before it the shoulder already gets {res['before_switch_shoulder_mean']:+.3e} from the coming request")
    print(f"   coil flux co-state, largest |lambda| of any joint at any step: {res['flux_costate_max_any_joint_any_step']:.1e}")
    print("   d(end angle)/d(shoulder action at step k), open loop, standing: " +
          " ".join(f"{r['d_end_angle_d_shoulder']:+.3f}" for r in res["rows"]))
    print("   " + "; ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in res["pass"].items()))


def _style(ax, GRID, INK2):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def window_figure(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA, GRID, INK, INK2 = "#257de0", "#f47230", "#00b894", "#e6e6e6", "#1f1f1f", "#6b6b6b"
    rows, sw = res["rows"], res["switch_step"]
    k = [r["step"] for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6), constrained_layout=True)
    ax = axes[0]
    ax.plot(k, [r["d_shoulder_from_request"] for r in rows], color=BLUE, lw=2, marker="o", ms=6,
            label="the learner's (closed loop)")
    ax.plot(k, [r["d_shoulder_from_request_open_loop"] for r in rows], color=ORANGE, lw=2, marker="o", ms=6,
            label="the same actions, open loop")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("what the request does to d(objective)/d(action):\nright shoulder pitch", fontsize=9.5, color=INK, loc="left")
    ax = axes[1]
    for name, col in (("Left_Ankle_Pitch", BLUE), ("Right_Ankle_Pitch", ORANGE)):
        ax.plot(k, [r[f"d_{name}_from_request"] for r in rows], color=col, lw=2, marker="o", ms=6, label=name)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("... and to the ankle pitch actions (balance)", fontsize=9.5, color=INK, loc="left")
    ax = axes[2]
    for q, col in (("angle", BLUE), ("momentum", ORANGE)):
        ax.semilogy(k + [len(k)], [r[f"costate_{q}"] for r in rows] + [res["costate_end"][q]], color=col, lw=2,
                    marker="o", ms=5, label=f"shoulder {q}")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.annotate(f"coil flux: 0 at every step\n(largest of any joint {res['flux_costate_max_any_joint_any_step']:.0e})",
                (0.03, 0.42), xycoords="axes fraction", ha="left", fontsize=8, color=INK2)
    ax.set_title("co-state of the right shoulder (median |lambda|),\nfrom the window's end back to its start",
                 fontsize=9.5, color=INK, loc="left")
    ax = axes[3]
    ax.plot(k, [r["d_end_angle_d_shoulder"] for r in rows], color=BLUE, lw=2, marker="o", ms=6)
    ax.axhline(0.0, color=INK2, lw=0.8)
    ax.set_title("why the first steps point the other way: d(arm angle at the\nwindow's end)/d(shoulder action at step k), "
                 "1 robot, open loop", fontsize=9.5, color=INK, loc="left")
    ax.set_ylabel("rad per unit action (+ = arm back/down)", fontsize=8, color=INK2)
    for a in axes[:3]:
        a.axvline(sw - 0.5, color=INK2, lw=1, ls=(0, (3, 3)))
    axes[3].set_xlabel("control step k (the window ends after step 19)", fontsize=8, color=INK2)
    _style(axes[3], GRID, INK2)
    for a in axes[:3]:
        a.set_xlabel("control step in the window (20 ms each); dashed: the request switches on", fontsize=8, color=INK2)
        _style(a, GRID, INK2)
    axes[0].set_ylabel("objective per unit action (with - without request)", fontsize=8, color=INK2)
    fig.suptitle(f"S3: one window of the learner, {res['robots']} robots, the request on from step {sw}",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- S4: open loop
def _openloop_case(args, cost: str, K: int) -> dict:
    from mbrl.grad.probe_step import OpenLoop
    from mbrl.grad.train import window
    dt, B = torch.float64, args.robots
    params = replace(ArmParams(), cost=cost, score_first_s=0.2, score_on_s=1e3, score_off_s=1.0)
    torch.manual_seed(args.seed)
    env = GradArm(B, seed=args.seed, schedule="score", params=params, dtype=dt)
    net = widen(args.start, 1, json.loads(SPREADS.read_text())).to(dt)

    def rule_a(obs):
        a = net(obs)
        a[:, AC.RSP_ACTION] = env.task.rule_action(env.mem["ref"], "A")
        return a

    with torch.no_grad():                    # the request is on from 0.2 s: settle into rule A's hold
        for _ in range(int(round(args.settle_s / POLICY_DT))):
            env.between_steps()
            env.step(rule_a(env.observe()))
        start, gen = _clone(env.get_state()), env.gen.get_state()
        A0 = []
        for _ in range(K):
            env.between_steps()
            a = rule_a(env.observe())
            A0.append(a.clone())
            env.step(a)
        A0 = torch.stack(A0)

    def measure(A):
        env.set_state(_clone(start))
        env.gen.set_state(gen)
        ang = []
        with torch.no_grad():
            for k_ in range(K):
                env.between_steps()
                env.step(A[k_])
                ang.append(env.plant.q[:, 7 + RSP].clone())
        ang = torch.rad2deg(torch.stack(ang))                                   # (K, B)
        half = slice(K // 2, K)
        sent = slice(K // 2, max(K - 1, K // 2 + 1))   # the last action never reaches the motor inside the window (S1)
        return {"hold_action": float(A[sent, :, AC.RSP_ACTION].mean()), "angle_end_deg": float(ang[-1].mean()),
                "hold_action_with_last_step": float(A[half, :, AC.RSP_ACTION].mean()),
                "angle_last_half_deg": float(ang[half].mean()), "fell": int(env.fallen().sum()),
                "action_curve": A[:, :, AC.RSP_ACTION].mean(1).tolist(), "angle_curve_deg": ang.mean(1).tolist()}

    wargs = SimpleNamespace(steps=K, clip=1e9, action_noise=0.0, gamma=0.99, terminal_seconds=1.0,
                            terminal_kinetic=1.0, fall_weight=1.0)
    actions = A0.clone().requires_grad_(True)
    opt = torch.optim.Adam([actions], lr=args.lr)
    first = measure(A0)
    objectives, t0 = [], time.time()
    for it in range(args.iterations):
        env.set_state(_clone(start))
        env.gen.set_state(gen)
        out = window(env, OpenLoop(actions.detach()), wargs)
        objectives.append(out["stats"]["objective"])
        opt.zero_grad()
        actions.grad = -out["g"].to(actions.dtype)          # Adam goes down: minus d(objective)/d(action)
        opt.step()
    last = measure(actions.detach())
    print(f"[openloop] {cost:12s} K {K:3d}: hold action {first['hold_action']:+.3f} -> {last['hold_action']:+.3f} "
          f"(rule B -2.212), arm {first['angle_last_half_deg']:+.1f} -> {last['angle_last_half_deg']:+.1f} deg, "
          f"objective {objectives[0]:+.5f} -> {objectives[-1]:+.5f}, fell {last['fell']}  ({time.time() - t0:.0f} s)",
          flush=True)
    return {"cost": cost, "K": K, "first": first, "last": last, "objective": objectives,
            "seconds": round(time.time() - t0, 1)}


def openloop(args) -> dict:
    res = {"robots": args.robots, "iterations": args.iterations, "lr": args.lr, "rule_A_action": -1.770,
           "rule_B_action": -2.212, "cases": []}
    for cost in ("a1", "stand+track"):
        for K in args.ks:
            res["cases"].append(_openloop_case(args, cost, K))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "openloop.json").write_text(json.dumps(res, indent=1) + "\n")
    openloop_figure(res, OUT / "openloop.png")
    return res


def openloop_figure(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    COLS = {5: "#257de0", 20: "#f47230", 50: "#00b894"}
    GRID, INK, INK2 = "#e6e6e6", "#1f1f1f", "#6b6b6b"
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), constrained_layout=True)
    for col, cost in enumerate(("a1", "stand+track")):
        cases = [c for c in res["cases"] if c["cost"] == cost]
        ax_a, ax_q = axes[0, col], axes[1, col]
        for c in cases:
            K = c["K"]
            ms = [20 * (k + 1) for k in range(K)]
            ax_a.plot(ms, c["last"]["action_curve"], color=COLS.get(K, "#6a4ce2"), lw=2, label=f"K = {K} steps, optimised")
            ax_q.plot(ms, c["last"]["angle_curve_deg"], color=COLS.get(K, "#6a4ce2"), lw=2)
        c0 = cases[-1]
        ax_a.plot([20 * (k + 1) for k in range(c0["K"])], c0["first"]["action_curve"], color=INK2, lw=1,
                  ls=(0, (3, 3)), label="start: rule A")
        for y, name in ((res["rule_B_action"], "rule B"), (res["rule_A_action"], "rule A")):
            ax_a.axhline(y, color=INK2, lw=0.8)
            ax_a.annotate(name, (1.0, y), xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                          ha="right", fontsize=8, color=INK2)
        ax_q.axhline(-90.0, color=INK2, lw=0.8)
        ax_q.annotate("horizontal", (1.0, -90.0), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                      textcoords="offset points", ha="right", fontsize=8, color=INK2)
        title = "A1 cost (one reference pose)" if cost == "a1" else "old stand cost + arm_track (C1)"
        ax_a.set_title(f"{title}: right shoulder action", fontsize=9.5, color=INK, loc="left")
        ax_q.set_title(f"{title}: right shoulder angle", fontsize=9.5, color=INK, loc="left")
        ax_a.set_ylabel("action", fontsize=8, color=INK2)
        ax_q.set_ylabel("deg (negative = forward, up)", fontsize=8, color=INK2)
        for a in (ax_a, ax_q):
            a.set_xlabel("ms into the window", fontsize=8, color=INK2)
            _style(a, GRID, INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"S4: a window's actions optimised directly (no network), from rule A's hold; "
                 f"{res['iterations']} Adam steps of {res['lr']}.\nThe last action never reaches the motor "
                 f"inside the window: only the action costs move it", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.savefig(path, dpi=130)
    plt.close(fig)


LINK_TITLES = {"target_sent": "PD target the driver receives", "volts": "coil volts", "flux": "coil flux",
               "current": "coil current", "torque": "motor torque", "momentum": "joint momentum", "angle": "joint angle"}


def chain_figure(res: dict, run: str, path: Path) -> None:
    """Small multiples, one per link: d(link)/d(action) over the ms after the nudged action.  Central difference =
    line (every 1 ms), autograd = dots (end of the control steps it was taken at); the last panel is d(objective)/
    d(action) for every action of the window, the learner's co-state pass against one graph."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, GRID, INK, INK2 = "#257de0", "#f47230", "#e6e6e6", "#1f1f1f", "#6b6b6b"
    r = res["runs"][run]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), constrained_layout=True)
    lag = r["zeros"]["delay"]["ms_until_the_motor_sees_it"]
    for ax, link in zip(axes.flat, LINKS):
        ax.plot(r["curves"]["ms"], r["curves"][link], color=BLUE, lw=2, label="central difference (1 ms)")
        rows = r["links"][link]["rows"]
        ax.plot([x["ms_after_action"] for x in rows], [x["autograd"] for x in rows], "o", ms=8, color=ORANGE,
                markeredgecolor="white", markeredgewidth=2, label="autograd", zorder=3)
        if lag is not None:
            ax.axvline(lag, color=INK2, lw=1, ls=(0, (3, 3)))
        worst = r["links"][link]["max_rel_error"]
        ax.set_title(f"{LINK_TITLES[link]}\nworst rel. error {worst:.0e}", fontsize=9.5, color=INK, loc="left")
        ax.set_ylabel(f"{UNITS[link]} per unit action", fontsize=8, color=INK2)
        ax.set_xlabel("ms after the action", fontsize=8, color=INK2)
    ax = axes.flat[-1]
    k = list(range(len(r["g_learner_rsp"])))
    ax.plot(k, r["g_one_graph_rsp"], color=BLUE, lw=2, label="one graph")
    ax.plot(k, r["g_learner_rsp"], "o", ms=8, color=ORANGE, markeredgecolor="white", markeredgewidth=2,
            label="learner (co-state, step by step)", zorder=3)
    ax.axvline(r["k0"], color=INK2, lw=1, ls=(0, (3, 3)))
    z = r["zeros"]
    notes = [(r["k0"], "nudged")]
    if "slew" in z:
        notes.append((z["slew"]["k"], "slew holds"))
    trail = [t["k"] for t in z["trailing"]["rows"]]
    for k_, text in notes:
        ax.annotate(text, (k_, r["g_one_graph_rsp"][k_]), xytext=(0, 12 if text != "nudged" else -16),
                    textcoords="offset points", ha="center", fontsize=8, color=INK2)
    if trail:                       # one label for the window's last actions the motor never receives
        ax.annotate("never sent", (sum(trail) / len(trail), max(r["g_one_graph_rsp"][k_] for k_ in trail)),
                    xytext=(-4, 12), textcoords="offset points", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(0, len(k), 2))
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.set_title(f"d(objective)/d(action) per control step\nlearner vs one graph "
                 f"{r['objective']['rel_learner_vs_one_graph_all_entries']:.0e}", fontsize=9.5, color=INK, loc="left")
    ax.set_xlabel("control step in the window (20 ms each)", fontsize=8, color=INK2)
    ax.set_ylabel("objective per unit action", fontsize=8, color=INK2)
    for a in axes.flat:
        a.grid(True, color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
        a.tick_params(colors=INK2, labelsize=8)
    h, l_ = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="outside upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"S1: the derivative of {res['joint']}'s action at step {r['k0']}, link by link "
                 f"(delay {' to '.join(f'{d:g}' for d in sorted(set(r['delay_ms'])))} ms)\n"
                 f"dashed: the motor first receives the nudged target, {lag} ms after the action",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- S6: arm_track's weight
def weights(args) -> dict:
    from mbrl.grad.train import OBS_NOISE, window
    dt, K = torch.float64, args.steps
    wargs = SimpleNamespace(steps=K, clip=3.0, action_noise=0.05, gamma=0.99, terminal_seconds=1.0,
                            terminal_kinetic=1.0, fall_weight=1.0)          # train.py's defaults
    net = widen(args.start, 1, json.loads(SPREADS.read_text())).to(dt)
    rows, t0 = [], time.time()
    for w in args.weights:
        torch.manual_seed(args.seed)
        env = GradArm(args.robots, seed=args.seed, schedule="train", params=ArmParams(w_track=w), dtype=dt,
                      obs_noise=OBS_NOISE, push_dv=0.3, delay_ms=(10.0, 70.0))
        with torch.no_grad():
            for _ in range(int(round(args.settle_s / POLICY_DT))):
                env.between_steps()
                env.step(net(env.observe()), env.draw_pushes())
        per = []
        for _ in range(args.windows):
            out = window(env, net, wargs)
            a, st = out["arm"], out["stats"]
            per.append({"median_on": a.get("median_on", float("nan")), "median_off": a.get("median_off", float("nan")),
                        "median_all": st["grad_median"], "clipped_on": a.get("clipped_on", float("nan")),
                        "clipped_off": a.get("clipped_off", float("nan")), "clipped_all": st["clipped"],
                        "request_share": a.get("request_share", 0.0),
                        "track_error_on_deg": a.get("track_error_on_deg", float("nan"))})
            if bool(out["fell"].any()):
                env.reset(out["fell"].nonzero().flatten())
        mean = {k: sum(r[k] for r in per) / len(per) for k in per[0]}
        mean["ratio_on"] = mean["median_on"] / mean["median_all"]
        mean["ratio_off"] = mean["median_off"] / mean["median_all"]
        rows.append({"w_track": w, **mean, "windows": per})
        print(f"[weights] w_track {w:5.2f}: raising robots {mean['median_on']:.3g} = {mean['ratio_on']:.2f} x the "
              f"batch median {mean['median_all']:.3g} (others {mean['ratio_off']:.2f} x); cut: raising "
              f"{mean['clipped_on']:.0%}, others {mean['clipped_off']:.0%}; request on {mean['request_share']:.0%}, "
              f"arm error {mean['track_error_on_deg']:.1f} deg  ({time.time() - t0:.0f} s)", flush=True)
    inside = [r for r in rows if 1.0 <= r["ratio_on"] <= 3.0]
    chosen = min(inside, key=lambda r: abs(r["ratio_on"] - 2.0))["w_track"] if inside else None
    res = {"robots": args.robots, "steps": K, "windows": args.windows, "settle_s": args.settle_s, "seed": args.seed,
           "rows": rows, "chosen": chosen, "rule": "ratio of the raising robots' median to the batch median inside "
           "1-3, nearest 2", "wall_s": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "weights.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"[weights] chosen w_track: {chosen}  -> {OUT / 'weights.json'}")
    return res


# ----------------------------------------------------------------------------- the bars of the stages
S4_BAR = 0.11            # action units, about 5 deg of arm angle (the main bar); the author kept it on 3 Dec 2026
S5_RULE_A_DEG = (15.0, 30.0)   # "about 21 deg low" (D9), measured against horizontal, so with the reference's lag
S5_RULE_B_DEG = 5.0


def _logs(name: str) -> Path:
    return paths.REPO / "logs" / name


def _last_eval(run: Path) -> dict:
    rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines() if x.strip()]
    ev = [r for r in rows if "Arm/hold_error_deg" in r]
    if not ev:
        raise SystemExit(f"{run}: no in-run evaluation in metrics.jsonl")
    return ev[-1]


def bars(stage: str, run: str | None = None) -> dict:
    """{bar: (passed, the numbers)} of one stage, from the files the stage wrote."""
    J = lambda name: json.loads((OUT / name).read_text())  # noqa: E731
    out = {}
    if stage == "S0":
        a = J("answer.json")
        out["peak reference speed <= 6 rad/s"] = (a["peak_reference_speed_rad_s"] <= 6.0,
                                                   f"{a['peak_reference_speed_rad_s']:.2f} rad/s")
        out["spreads written (steps/A1_spreads.json)"] = (SPREADS.exists(), str(SPREADS.name))
    elif stage == "S1":
        c = J("chain.json")
        for runname, checks in c["pass"].items():
            for k, ok in checks.items():
                out[f"{runname}: {k}"] = (bool(ok), "")
    elif stage == "S3":
        w = J("window.json")
        for k, ok in w["pass"].items():
            out[k] = (bool(ok), f"ankles {w['ankles_after_switch_mean_abs']:.2e}")
    elif stage == "S4":
        o = J("openloop.json")
        rb = o["rule_B_action"]
        for case in o["cases"]:
            if case["cost"] != "a1":
                continue
            d = abs(case["last"]["hold_action"] - rb)
            txt = f"{case['last']['hold_action']:+.3f} vs rule B {rb:+.3f}: {d:.3f}"
            if case["K"] == 50:
                out[f"K = 50: hold action within {S4_BAR} of rule B"] = (d <= S4_BAR, txt)
            else:
                print(f"  (not a bar) K = {case['K']}: {txt}")
    elif stage == "S5":
        rows = {k: J(f"baselines_{k}.json")["mean"] for k in ("start", "A", "B")}
        a, b, st = rows["A"]["hold_error_deg"], rows["B"]["hold_error_deg"], rows["start"]["hold_error_deg"]
        out[f"rule A {S5_RULE_A_DEG[0]:g}-{S5_RULE_A_DEG[1]:g} deg low"] = (S5_RULE_A_DEG[0] <= a <= S5_RULE_A_DEG[1],
                                                                          f"{a:.2f} deg")
        out[f"rule B within {S5_RULE_B_DEG:g} deg"] = (b <= S5_RULE_B_DEG, f"{b:.2f} deg")
        out["start policy ignores the request"] = (st > 60.0, f"{st:.1f} deg")
    elif stage == "S6-weight":
        w = J("weights.json")
        out["a weight with the raising robots at 1-3 x the batch median"] = (w["chosen"] is not None,
                                                                             f"w_track {w['chosen']}")
    elif stage in ("S6-null", "S6-laptop"):
        r = _logs(run)
        start = json.loads((r / "start_eval.json").read_text())
        last = _last_eval(r)
        falls, watts = last["Arm/guard_falls"], last["Arm/guard_W"]
        out["stand guard: falls with the arm settled home <= start + 2 points"] = (
            falls <= start["Arm/guard_falls"] + 0.02, f"{falls:.1%} (start {start['Arm/guard_falls']:.1%})")
        out["stand guard: watts with the arm settled home <= start + 10 %"] = (
            watts <= 1.10 * start["Arm/guard_W"], f"{watts:.2f} W (start {start['Arm/guard_W']:.2f} W)")
        if stage == "S6-laptop":
            h0, h1 = start["Arm/hold_error_deg"], last["Arm/hold_error_deg"]
            out["hold error falls"] = (h1 < h0, f"{h0:.1f} -> {h1:.1f} deg at update {last['iteration']}")
    else:
        raise SystemExit(f"unknown stage {stage}")
    return out


def print_bars(stage: str, run: str | None = None) -> int:
    res = bars(stage, run)
    for k, (ok, txt) in res.items():
        print(f"[{stage}] {'PASS' if ok else 'FAIL'}  {k}" + (f"  ({txt})" if txt else ""))
    missed = [k for k, (ok, _) in res.items() if not ok]
    print(f"[{stage}] " + ("all bars passed" if not missed else f"MISSED {len(missed)} bar(s)"))
    return 1 if missed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("answer", help="S0: the known answer in the pH plant")
    a.add_argument("--start", type=Path, default=START)
    a.add_argument("--seconds", type=float, default=8.0)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--see", choices=("home", "raw", "widened"), default="home",
                   help="what the stand network sees of the right arm (see above)")
    c = sub.add_parser("chain", help="S1: the derivative followed link by link")
    c.add_argument("--start", type=Path, default=START)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--steps", type=int, default=20, help="control steps in the window (K)")
    c.add_argument("--window-s", type=float, default=0.4, help="the window starts here")
    c.add_argument("--request-s", type=float, default=0.5, help="the request comes on here (inside the window)")
    c.add_argument("--eps", type=float, default=1e-5, help="the nudge of the action")
    c.add_argument("--figure-only", action="store_true", help="redraw the figures from chain.json")
    w = sub.add_parser("window", help="S3: one window of the learner, step by step")
    w.add_argument("--start", type=Path, default=START)
    w.add_argument("--seed", type=int, default=1)
    w.add_argument("--robots", type=int, default=16)
    w.add_argument("--steps", type=int, default=20)
    w.add_argument("--switch", type=int, default=5, help="the request switches on at this window step")
    w.add_argument("--settle-s", type=float, default=1.0, help="standing before the window")
    w.add_argument("--figure-only", action="store_true", help="redraw window.png from window.json")
    o = sub.add_parser("openloop", help="S4: a window's actions optimised directly")
    o.add_argument("--start", type=Path, default=START)
    o.add_argument("--seed", type=int, default=1)
    o.add_argument("--robots", type=int, default=2)
    o.add_argument("--ks", type=int, nargs="+", default=[5, 20, 50])
    o.add_argument("--iterations", type=int, default=25)
    o.add_argument("--lr", type=float, default=0.05)
    o.add_argument("--settle-s", type=float, default=2.5, help="request on from 0.2 s: into rule A's hold")
    o.add_argument("--figure-only", action="store_true", help="redraw openloop.png from openloop.json")
    g = sub.add_parser("weights", help="S6: arm_track's weight against the batch's gradient median")
    g.add_argument("--start", type=Path, default=START)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--robots", type=int, default=16)
    g.add_argument("--steps", type=int, default=20)
    g.add_argument("--windows", type=int, default=3)
    g.add_argument("--settle-s", type=float, default=3.0)
    g.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 4.0, 8.0])
    b = sub.add_parser("bars", help="a stage's bars from its saved numbers; exit 1 on a miss")
    b.add_argument("stage", choices=("S0", "S1", "S3", "S4", "S5", "S6-weight", "S6-null", "S6-laptop"))
    b.add_argument("--run", default=None, help="S6-null, S6-laptop: the run's name under logs/")
    args = ap.parse_args()
    if args.cmd == "bars":
        raise SystemExit(print_bars(args.stage, args.run))
    if args.cmd == "weights":
        weights(args)
    if args.cmd == "window" and args.figure_only:
        window_figure(json.loads((OUT / "window.json").read_text()), OUT / "window.png")
    elif args.cmd == "window":
        _print_window(window_check(args))
    if args.cmd == "openloop" and args.figure_only:
        openloop_figure(json.loads((OUT / "openloop.json").read_text()), OUT / "openloop.png")
    elif args.cmd == "openloop":
        res = openloop(args)
        print(f"-> {OUT / 'openloop.json'}, openloop.png")
    if args.cmd == "chain":
        res = json.loads((OUT / "chain.json").read_text()) if args.figure_only else chain(args)
        if not args.figure_only:
            _print_chain(res)
        for run, name in (("fixed_20ms", "chain.png"), ("random_10_70ms", "chain_random_delay.png")):
            chain_figure(res, run, OUT / name)
        print(f"-> {OUT / 'chain.json'}, chain.png, chain_random_delay.png")
    if args.cmd == "answer":
        res = answer(args)
        print(json.dumps({k: v for k, v in res.items() if k != "arm_input_spreads"}, indent=1))
        print("right-arm input spreads (column: network / over a rule-B raise):")
        for c, v in res["arm_input_spreads"].items():
            print(f"  {c:3d}: {v['network']:.4f} / {v['rule_B_raise']:.4f}")
        print(f"-> {res['file']}" + (f", widened spreads -> {res['spreads_written']}" if "spreads_written" in res else ""))


if __name__ == "__main__":
    main()
