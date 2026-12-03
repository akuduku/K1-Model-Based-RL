r"""Score a run of the gradient learner (standing or walking): the row for the thesis table, by the same rule every
time.  The task comes from the run's config.json (runs from before W5 have none: standing).

    python -m mbrl.grad.score grad-stand-v1c                 # a run fetched to outputs/kaggle/<name>/
    python -m mbrl.grad.score logs/grad-stand-laptop         # or the folder with metrics.jsonl and deploy_<it>.bin
    python -m mbrl.grad.score grad-stand-v1c --update 155    # another checkpoint of the same run

Standing:
1. The checkpoint that counts (docs/EXPERIMENTS.md, rule 6): the best evaluation inside the run, i.e. the fewest
   falls with pushes, and among equals the lowest power.
2. That checkpoint again, on robots the run has not seen: `--seeds` x `-B` episodes of 10 s on the C++ pH plant with
   pushes and noise (Full Body rl/stand/evaluate.py), once without disturbances, and 20 s in MuJoCo, quiet and
   pushed (rl/stand/eval_mujoco.py).
3. Prints the numbers and the row for the table in docs/EXPERIMENTS.md.

A1 (arm): the checkpoint that counts is the lowest hold error among the in-run evaluations that pass the stand guard
(falls with no raise asked at most the start policy's + 2 points, its watts at most + 10 %; start_eval.json).  Four
rows: the start policy (the request ignored), rule A, rule B, the learner; each 3 seeds x 128 robots x 60 s on the C++
plant (Full Body rl/arm/evaluate.py), quiet once, and in MuJoCo quiet and pushed (rl/arm/eval_mujoco.py).  The
shoulder's own energy (supplied, copper, gearbox per joint) and the arm's height energy come from the Python plant
(mbrl/grad/arm_env.py GradArm, scoring schedule) for rule B and the learner.  -> outputs/steps/A1/score.json.

Walking (W5): the same, per command of Full Body rl/walk/evaluate.py COMMANDS (stand, forward 0.5 and 1.0 m/s, back
0.5, sideways 0.5, turn 1 rad/s).  The checkpoint that counts: the fewest falls over the six commands, and among
equals the lowest speed error.  MuJoCo: rl/walk/eval_mujoco.py, 20 s per command, quiet and pushed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from itertools import accumulate
from pathlib import Path

import torch

from mbrl import paths

REPO = Path(__file__).resolve().parents[2]


def find_run(name: str) -> Path:
    """The folder that holds metrics.jsonl: a path, or the name of a run fetched from Kaggle."""
    for c in (Path(name), REPO / "outputs" / "kaggle" / name / "runs" / name, REPO / "logs" / name):
        if (c / "metrics.jsonl").exists():
            return c
        inner = sorted(c.glob("runs/*/metrics.jsonl"))
        if inner:
            return inner[0].parent
    raise FileNotFoundError(f"no metrics.jsonl for {name!r} (tried the path, outputs/kaggle/{name}/runs/{name}, logs/{name})")


def task_of(run: Path) -> str:
    config = run / "config.json"
    return json.loads(config.read_text()).get("task", "stand") if config.exists() else "stand"


def clock_of(run: Path) -> bool:
    """W5c: the run's policy takes the gait clock (77 inputs, the firmware's walk_clock agent)."""
    config = run / "config.json"
    return config.exists() and json.loads(config.read_text()).get("gait_clock", 0.0) > 0


def best_checkpoint(run: Path, task: str = "stand") -> tuple[dict, list]:
    """-> (the row of the best in-run evaluation that has a deploy file, all rows with their hours added).
    Standing: fewest falls, then the lowest power.  Walking: fewest falls, then the lowest speed error (none
    measured, because every robot fell early: last)."""
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    for r, seconds in zip(rows, accumulate(r.get("Cost/seconds", 0.0) for r in rows)):
        r["hours"] = seconds / 3600
    scored = [r for r in rows if "Eval/fell" in r and (run / f"deploy_{r['iteration']}.bin").exists()]
    if not scored:
        raise ValueError(f"{run}: no evaluation with a deploy_<it>.bin beside it")
    if task == "arm":
        start = json.loads((run / "start_eval.json").read_text()) if (run / "start_eval.json").exists() else None
        # the stand guard: no raise asked and the arm's reference home ("settled"); runs evaluated before 3 Dec
        # have only "request off" (which includes lowering the arm)
        f, w = (("Eval/fell_settled", "Eval/watts_settled") if start is not None and "Eval/fell_settled" in start
                else ("Eval/fell_request_off", "Eval/watts_request_off"))
        guard_ok = lambda r: start is None or (  # noqa: E731
            r.get(f, 1.0) <= start[f] + 0.02 and r.get(w, float("inf")) <= 1.10 * start[w])
        passing = [r for r in scored if guard_ok(r)]
        if not passing:
            raise ValueError(f"{run}: no in-run evaluation passes the stand guard")
        return min(passing, key=lambda r: r["Eval/hold_error_deg"]), rows
    if task == "walk":
        error = lambda r: r["Eval/speed_error"] if r["Eval/speed_error"] == r["Eval/speed_error"] else float("inf")  # noqa: E731
        return min(scored, key=lambda r: (r["Eval/fell"], error(r))), rows
    return min(scored, key=lambda r: (r["Eval/fell"], r["Eval/watts"])), rows


def on_ph(policy_file: Path, robots: int, seed: int, quiet: bool) -> dict:
    from rl.kick import policy as P
    from rl.stand.env import StandConfig, StandEnv
    from rl.stand.evaluate import play
    from rl.stand.evaluate import quiet as make_quiet

    cfg = StandConfig(num_envs=robots, device="cpu", dtype="float32", seed=seed)
    env = StandEnv(make_quiet(cfg) if quiet else cfg)
    policy, _ = P.load(str(policy_file), "cpu")
    with torch.no_grad():
        return play(env, lambda o: policy(o["policy"]))


def in_mujoco(policy_file: Path, push: float, seconds: float = 20.0) -> str:
    cmd = [sys.executable, str(paths.full_body_root() / "rl" / "stand" / "eval_mujoco.py"), "--policy", str(policy_file),
           "--seconds", str(seconds), "--push", str(push)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    lines = [line for line in out.stdout.splitlines() if "max tilt" in line]
    return lines[-1] if lines else f"failed: {out.stderr.strip().splitlines()[-1] if out.stderr.strip() else 'no output'}"


# ---------------------------------------------------------------------------------------------------- walking (W5)
def walk_on_ph(policy_file: Path, robots: int, seed: int, quiet: bool, clock: bool = False) -> dict:
    """-> {command: rl/walk/evaluate.py play's numbers} for its six COMMANDS, 10 s each from standing."""
    from rl.walk.env import WalkConfig, WalkEnv
    from rl.walk.env import quiet as make_quiet
    from rl.walk.evaluate import COMMANDS, load, play

    cfg = WalkConfig(num_envs=robots, device="cpu", dtype="float32", seed=seed, gait_clock=clock)
    env = WalkEnv(make_quiet(cfg) if quiet else cfg)
    act = load(str(policy_file), env)
    with torch.no_grad():
        return {c: play(env, act, c) for c in COMMANDS}


def walk_in_mujoco(policy_file: Path, push: float, seconds: float = 20.0, clock: bool = False) -> list[str]:
    """rl/walk/eval_mujoco.py: one robot per command in MuJoCo through the firmware's loop -> its lines."""
    cmd = [sys.executable, str(paths.full_body_root() / "rl" / "walk" / "eval_mujoco.py"), "--policy", str(policy_file),
           "--seconds", str(seconds), "--push", str(push)] + (["--gait-clock"] if clock else [])
    out = subprocess.run(cmd, capture_output=True, text=True)        # exit code 1 means: a robot fell
    lines = [line.strip() for line in out.stdout.splitlines() if line.strip().startswith("command")]
    return lines or [f"failed: {out.stderr.strip().splitlines()[-1] if out.stderr.strip() else 'no output'}"]


def nanmean(xs) -> float:
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def score_walk(run: Path, chosen: dict, best: dict, rows: list, args) -> None:
    from rl.walk.evaluate import COMMANDS, command_name

    it = chosen["iteration"]
    policy_file = run / f"deploy_{it}.bin"
    print(f"run {run}")
    print("in-run evaluations (update: falls over the six commands, speed error, power):  "
          + "  ".join(f"{r['iteration']}: {100 * r['Eval/fell']:.1f} %, {r['Eval/speed_error']:.2f} m/s, "
                      f"{r['Eval/watts']:.0f} W" for r in rows if "Eval/fell" in r))
    print(f"best in-run evaluation: update {best['iteration']} ({100 * best['Eval/fell']:.1f} % falls, "
          f"{best['Eval/speed_error']:.2f} m/s speed error).  Scoring update {it}: "
          f"{chosen['Cost/executed_steps'] / 1e6:.2f} M environment steps, {chosen['hours']:.1f} h"
          + (f", requests x {chosen['Curriculum/command_scale']:g}" if "Curriculum/command_scale" in chosen else "")
          + ".", flush=True)
    per = {c: [] for c in COMMANDS}
    for seed in args.seeds:
        for c, r in walk_on_ph(policy_file, args.robots, seed, quiet=False, clock=clock_of(run)).items():
            per[c].append(r)
        print(f"  pH plant, pushes and noise, seed {seed}: done", flush=True)
    print(f"pH plant, pushes and noise ({len(args.seeds)} seed{'s' if len(args.seeds) > 1 else ''} x {args.robots} "
          f"robots, 10 s per command):")
    print(f"  {'command':>8s} {'fell':>12s} {'speed error':>12s} {'yaw error':>10s} {'speed':>7s} {'power':>8s} {'J per m':>8s}")
    table, fell_all, n_all = {}, 0, 0
    for c in COMMANDS:
        fell = sum(round(r["fell"] * r["robots"]) for r in per[c])
        n = sum(r["robots"] for r in per[c])
        m = {k: nanmean([r[k] for r in per[c]]) for k in ("speed_error", "yaw_rate_error", "speed", "watts", "joule_per_m")}
        table[c] = (fell, n, m)
        fell_all, n_all = fell_all + fell, n_all + n
        print(f"  {command_name(c):>8s} {fell:4d} of {n:4d} {m['speed_error']:8.3f} m/s {m['yaw_rate_error']:6.3f}/s "
              f"{m['speed']:6.2f} {m['watts']:6.1f} W {m['joule_per_m']:8.1f}", flush=True)
    q = walk_on_ph(policy_file, args.robots, args.seeds[0], quiet=True, clock=clock_of(run))
    print(f"  pH plant, quiet (seed {args.seeds[0]}): "
          + ", ".join(f"{command_name(c)} {100 * r['fell']:.0f} % fell, {r['speed_error']:.2f} m/s" for c, r in q.items()))
    if not args.no_mujoco:
        for push in (0.0, 0.3):
            print(f"  MuJoCo, 20 s per command, push {push:g} m/s:")
            for line in walk_in_mujoco(policy_file, push, clock=clock_of(run)):
                print(f"    {line}", flush=True)
    fwd = table[(0.5, 0.0, 0.0)][2]
    print("\nrow for docs/EXPERIMENTS.md (falls over all six commands; speed error, power and energy per metre at "
          "0.5 m/s forward):")
    print(f"| {run.name}, update {it} ({chosen['Cost/executed_steps'] / 1e6:.2f} M environment steps, "
          f"{chosen['hours']:.1f} h; scored with seeds {', '.join(map(str, args.seeds))} x {args.robots} robots x "
          f"6 commands) | {100 * fell_all / n_all:.1f} % | {fwd['speed_error']:.2f} m/s | {fwd['watts']:.0f} W | "
          f"{fwd['joule_per_m']:.0f} J/m |")


# ---------------------------------------------------------------------------------------------------- A1 (arm)
def arm_policies(run: Path, it: int) -> dict:
    """The four rows: name -> (policy(obs (B,73)) -> (B,22), rule or None)."""
    from rl.arm.evaluate import load_arm_policy
    config = json.loads((run / "config.json").read_text())
    resolve = lambda p: p if Path(p).is_absolute() or Path(p).exists() else REPO / p  # noqa: E731
    start = resolve(config.get("init_from") or "policies/grad-stand-v1c_80.pt")
    spreads_file = resolve(config.get("arm_spreads") or "steps/A1_spreads.json")
    spreads = json.loads(Path(spreads_file).read_text())
    net, _ = load_arm_policy(start, spreads, dtype=torch.float64)
    learner, _ = load_arm_policy(run / f"deploy_{it}.bin", dtype=torch.float64)
    return {"start (request ignored)": (net, None), "rule A": (net, "A"), "rule B": (net, "B"),
            f"learner, update {it}": (learner, None)}


def arm_on_ph(policy, rule, robots: int, seed: int, quiet: bool, seconds: float = 60.0) -> dict:
    from rl.arm.baselines import RulePolicy
    from rl.arm.env import ArmConfig, ArmEnv
    from rl.arm.env import quiet as make_quiet
    from rl.arm.evaluate import play
    cfg = ArmConfig(num_envs=robots, device="cpu", dtype="float32", seed=seed, schedule="score")
    env = ArmEnv(make_quiet(cfg) if quiet else cfg)
    net = policy if rule is None else RulePolicy(policy, rule, env.task, lambda: env.mem["ref"], n_in=73)
    with torch.no_grad():
        return play(env, lambda o: net(o["policy"].double()).float(), seconds)


def arm_energy(policy, rule, robots: int, seconds: float, seed: int = 3) -> dict:
    """The Python plant (per-joint book), scoring schedule, quiet: the shoulder's joules and watts over the holds (the
    last 0.5 s of each request), the arm's height energy there, and the whole robot's watts with no raise asked."""
    from mbrl.grad.arm_env import RSP, GradArm
    from mbrl.grad.env import POLICY_DT
    from rl.arm.baselines import RulePolicy
    from rl.arm.task import arm_height_energy
    torch.manual_seed(seed)
    env = GradArm(robots, seed=seed, schedule="score", dtype=torch.float64)
    net = policy if rule is None else RulePolicy(policy, rule, env.task, lambda: env.mem["ref"], n_in=73)
    p = env.task.p
    sums = {k: 0.0 for k in ("supplied", "copper", "gearbox", "height", "hold_n", "off_W", "off_n")}
    fell = torch.zeros(robots, dtype=torch.bool)
    with torch.no_grad():
        for _ in range(round(seconds / POLICY_DT)):
            env.between_steps()
            _, info = env.step(net(env.observe()))
            phase = env.mem["t"] - p.score_first_s
            period = p.score_on_s + p.score_off_s
            on = info["request"] > 0.5
            hold = on & (torch.remainder(phase, period) >= p.score_on_s - p.hold_tail_s) & ~fell
            off = ~on & ~fell
            if bool(hold.any()):
                q = env.plant.q
                q_home = q.clone()
                q_home[:, 7:] = env.contract.default_qpos
                sums["supplied"] += float(info["shoulder_supplied_J"][hold].sum())
                sums["copper"] += float(info["shoulder_copper_J"][hold].sum())
                sums["gearbox"] += float(info["shoulder_gearbox_J"][hold].sum())
                sums["height"] += float(arm_height_energy(env.model, q, q_home)[hold].sum())
                sums["hold_n"] += int(hold.sum())
            sums["off_W"] += float(info["supplied_W"][off].sum())
            sums["off_n"] += int(off.sum())
            fell |= env.fallen()
    n, m = max(sums["hold_n"], 1), max(sums["off_n"], 1)
    return {"shoulder_supplied_W_hold": sums["supplied"] / n / POLICY_DT,
            "shoulder_copper_W_hold": sums["copper"] / n / POLICY_DT,
            "shoulder_gearbox_W_hold": sums["gearbox"] / n / POLICY_DT,
            "arm_height_J_hold": sums["height"] / n, "robot_supplied_W_request_off": sums["off_W"] / m,
            "fell": int(fell.sum()), "robots": robots, "seconds": seconds, "joint": f"real joint {RSP}"}


def score_arm(run: Path, chosen: dict, best: dict, rows: list, args) -> None:
    from rl.arm.eval_mujoco import run as mujoco_run
    it = chosen["iteration"]
    print(f"run {run}")
    print("in-run evaluations (update: hold error, raises of 10, falls with the arm settled home, its watts):  "
          + "  ".join(f"{r['iteration']}: {r['Eval/hold_error_deg']:.1f} deg, {r['Eval/raises_completed']:.1f}, "
                      f"{100 * r.get('Eval/fell_settled', r['Eval/fell_request_off']):.1f} %, "
                      f"{r.get('Eval/watts_settled', r['Eval/watts_request_off']):.1f} W"
                      for r in rows if "Eval/hold_error_deg" in r))
    print(f"best in-run evaluation passing the stand guard: update {best['iteration']}.  Scoring update {it}: "
          f"{chosen['Cost/executed_steps'] / 1e6:.2f} M environment steps, {chosen['hours']:.1f} h.", flush=True)
    out = {"run": str(run), "update": it, "seeds": args.seeds, "robots": args.robots, "rows": {}}
    for name, (policy, rule) in arm_policies(run, it).items():
        per_seed = [arm_on_ph(policy, rule, args.robots, s, quiet=False, seconds=args.arm_seconds) for s in args.seeds]
        mean = {k: sum(r[k] for r in per_seed) / len(per_seed) for k in per_seed[0] if k not in ("robots", "seconds")}
        quiet = arm_on_ph(policy, rule, args.robots, args.seeds[0], quiet=True, seconds=args.arm_seconds)
        row = {"pH": mean, "pH_per_seed": per_seed, "pH_quiet": quiet}
        if not args.no_mujoco:
            row["mujoco"] = {f"push {push:g}": mujoco_run(policy, args.arm_seconds, push=push, rule=rule)
                             for push in (0.0, 0.3)}
        if rule == "B" or rule is None and name.startswith("learner"):
            row["energy_python_plant"] = arm_energy(policy, rule, args.energy_robots, args.energy_seconds)
        out["rows"][name] = row
        mj = row.get("mujoco", {})
        print(f"  {name:28s} pH: fell {100 * mean['fell']:.1f} %, raises {mean['raises_completed']:.2f} of 10, hold "
              f"error {mean['hold_error_deg']:.2f} deg, hold action {mean['hold_action']:+.3f}, {mean['watts']:.1f} W; "
              f"quiet {quiet['hold_error_deg']:.2f} deg"
              + "".join(f"; MuJoCo {k}: {v['raises_completed']:.0f} raises, {v['hold_error_deg']:.2f} deg"
                        + (f", FELL at {v['fell_at_s']:.1f} s" if v["fell_at_s"] is not None else "")
                        for k, v in mj.items()), flush=True)
        if "energy_python_plant" in row:
            e = row["energy_python_plant"]
            print(f"  {'':28s} Python plant, holds: shoulder supplied {e['shoulder_supplied_W_hold']:.2f} W, copper "
                  f"{e['shoulder_copper_W_hold']:.2f} W, gearbox {e['shoulder_gearbox_W_hold']:.3f} W, arm height "
                  f"{e['arm_height_J_hold']:.2f} J; whole robot with no raise asked {e['robot_supplied_W_request_off']:.1f} W",
                  flush=True)
    path = Path(args.out) if args.out else REPO / "outputs" / "steps" / "A1" / "score.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run name (outputs/kaggle/<name>) or the folder with metrics.jsonl")
    ap.add_argument("--update", type=int, default=None, help="score this checkpoint instead of the best in-run one")
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    ap.add_argument("-B", "--robots", type=int, default=128)
    ap.add_argument("--no-mujoco", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--energy-robots", type=int, default=16, help="arm: robots of the Python plant's energy readout")
    ap.add_argument("--energy-seconds", type=float, default=60.0)
    ap.add_argument("--arm-seconds", type=float, default=60.0, help="arm: episode length of the scoring (10 requests)")
    ap.add_argument("--out", default=None, help="arm: score.json's path (default outputs/steps/A1/score.json)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    run = find_run(args.run)
    task = task_of(run)
    best, rows = best_checkpoint(run, task)
    if args.update is not None:
        chosen = next((r for r in rows if r["iteration"] == args.update), None)
        if chosen is None or not (run / f"deploy_{args.update}.bin").exists():
            raise SystemExit(f"{run} has no deploy_{args.update}.bin")
    else:
        chosen = best
    if task == "walk":
        return score_walk(run, chosen, best, rows, args)
    if task == "arm":
        return score_arm(run, chosen, best, rows, args)
    it = chosen["iteration"]
    policy_file = run / f"deploy_{it}.bin"
    print(f"run {run}")
    print("in-run evaluations (update: falls with pushes, power):  "
          + "  ".join(f"{r['iteration']}: {100 * r['Eval/fell']:.1f} %, {r['Eval/watts']:.2f} W" for r in rows if "Eval/fell" in r))
    print(f"best in-run evaluation: update {best['iteration']} ({100 * best['Eval/fell']:.1f} % falls, "
          f"{best['Eval/watts']:.2f} W).  Scoring update {it}: {chosen['Cost/executed_steps'] / 1e6:.2f} M environment "
          f"steps, {chosen['hours']:.1f} h.", flush=True)

    fell = episodes = 0
    watts, tilt, stood = [], [], []
    for seed in args.seeds:
        r = on_ph(policy_file, args.robots, seed, quiet=False)
        n = round(r["fell"] * r["robots"])
        fell, episodes = fell + n, episodes + r["robots"]
        watts.append(r["watts"]), tilt.append(r["tilt_deg"]), stood.append(r["stood_s"])
        print(f"  pH plant, pushes and noise, seed {seed}: {n} of {r['robots']} fell ({100 * r['fell']:.1f} %), "
              f"{r['watts']:.2f} W, tilt {r['tilt_deg']:.2f} deg", flush=True)
    q = on_ph(policy_file, args.robots, args.seeds[0], quiet=True)
    print(f"  pH plant, quiet: {100 * q['fell']:.1f} % fell, {q['watts']:.2f} W, tilt {q['tilt_deg']:.2f} deg", flush=True)
    mean = lambda x: sum(x) / len(x)  # noqa: E731
    print(f"with pushes and noise: {fell} of {episodes} fell ({100 * fell / episodes:.1f} %), stood {mean(stood):.2f} s, "
          f"{mean(watts):.1f} W, tilt {mean(tilt):.2f} deg")
    if not args.no_mujoco:
        for push in (0.0, 0.3):
            print(f"  MuJoCo, 20 s, push {push:g} m/s: {in_mujoco(policy_file, push)}", flush=True)
    print("\nrow for docs/EXPERIMENTS.md:")
    print(f"| {run.name}, update {it} ({chosen['Cost/executed_steps'] / 1e6:.2f} M environment steps, {chosen['hours']:.1f} h; "
          f"scored with seeds {', '.join(map(str, args.seeds))} = {episodes} episodes) | {100 * fell / episodes:.1f} % | "
          f"{mean(stood):.2f} s | {mean(watts):.1f} W | {mean(tilt):.2f}° |")
    print(f"quiet: {100 * q['fell']:.1f} % falls, {q['watts']:.1f} W, tilt {q['tilt_deg']:.2f}°")


if __name__ == "__main__":
    main()
