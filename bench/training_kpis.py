r"""Training KPIs of two or more PPO runs, read only from what the GPU training logged (no policy is run).

    python bench/training_kpis.py <run folder A> <run folder B> [...] --out <analysis folder>

A run folder is a fetched Kaggle run (Training Polices/<...>/<N>_<run>): one subfolder runs/<run>/ with the
TensorBoard event files, and logs/train.log with rsl-rl's printout.  Colours follow the order of the run folders.

Writes, in --out:
    data/signals.csv        one row per run and update: total steps, PPO-loop hours, clock hours, every signal
    data/fall_windows.csv   one fall share per closed curriculum window
    data/meta.json          git commit, inputs, steps per update, which tag gave each signal, ...
    figures/D1..D4.{pdf,png}, figures/T1.md

Definitions (both runs use rsl-rl, 98,304 steps per update):
    total steps     (update + 1) x steps per update, the first "Total steps" of train.log
    PPO-loop hours  running sum of Perf/collection_time + Perf/learning_time, which is rsl-rl's "Time elapsed":
                    collecting and learning only, without in-run evaluations, checkpoints or videos
    clock hours     the event wall time of Perf/learning_time at the update minus at update 0
    fall share      falls / ended episodes over one curriculum window (50 updates).  The pH plant's walk logs it
                    once at the window's last update (Curriculum/fall_share); the team's k1_sprint holds the last
                    window's value on every update (Curriculum/fall_rate), with 0.0 before the first window and a
                    mixed value where the window edge falls inside an update.  The edge can slip, because the team
                    checks the window only on steps where a robot resets.  So the held value is read one update
                    after the edge (update % 50 == 1) and placed at the window's last update.

The script stops with an error instead of drawing something wrong: missing inputs, a NaN or infinite value, a signal
logged twice for one update, a per-update signal with a hole, a log whose "Total steps" restarts or goes backwards (a
resumed run is not supported), a held fall share that changes inside a window.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ("#2a78d6", "#eb6834", "#1b9e77", "#7570b3", "#e7298a", "#66a61e")  # pH blue, MuJoCo orange first
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CPU_SOLVE = "batched solve failed on the GPU"  # the pH plant's message when its linear solve falls back to the CPU
CAPTION = "1 seed per run. The runs' training settings differ; they are compared as they are."

# column: the tags that give it, in the spelling of the pH walk (Full Body rl/common/harness.py) and of the team's
# MuJoCo kit (Model Based RL kaggle/train_mujoco.py).  Every one is logged once per update.
SIGNALS = {
    "reward": ("Train/mean_reward",),
    "episode_length": ("Train/mean_episode_length",),  # policy steps; x policy_dt -> seconds
    "curriculum": ("Curriculum/command_scale", "Curriculum/top_speed"),
    "action_std": ("Policy/mean_std",),
    "entropy": ("Loss/entropy",),
    "value_loss": ("Loss/value",),
    "surrogate_loss": ("Loss/surrogate",),
    "symmetry_loss": ("Loss/symmetry",),
    "learning_rate": ("Loss/learning_rate",),
    "grad_actor": ("Grad/actor/total", "Grad/actor_norm_mean"),
    "grad_critic": ("Grad/critic/total", "Grad/critic_norm_mean"),
    "clip_actor": ("Grad/actor/clip_share", "Grad/actor_clipped_share"),
    "clip_critic": ("Grad/critic/clip_share", "Grad/critic_clipped_share"),
    "fps": ("Perf/total_fps",),
    "collection_s": ("Perf/collection_time",),
    "learning_s": ("Perf/learning_time",),
}
REQUIRED = ("collection_s", "learning_s")      # no time axis without them
LATE_START = ("reward", "episode_length")      # rsl-rl writes Train/* only once the first episode has ended
FALL_SPARSE, FALL_HELD = "Curriculum/fall_share", "Curriculum/fall_rate"
WANTED = {t for tags in SIGNALS.values() for t in tags} | {FALL_SPARSE, FALL_HELD}
TOTAL_STEPS = re.compile(r"^\s*Total steps:\s*(\d+)\s*$", re.MULTILINE)


class KPIError(Exception):
    """The logs cannot give a correct figure; the message says why."""


# ----------------------------------------------------------------------------------------------------- reading


def find_inputs(run: Path) -> tuple[list[Path], Path]:
    """The event files of runs/<run>/ and logs/train.log of one run folder."""
    subs = [p for p in (run / "runs").glob("*") if p.is_dir()] if (run / "runs").is_dir() else []
    if len(subs) != 1:
        raise KPIError(f"{run}: expected one folder in runs/, found {len(subs)}")
    files = sorted(subs[0].glob("events.out.tfevents.*"))
    if not files:
        raise KPIError(f"{subs[0]}: no events.out.tfevents.* files")
    log = run / "logs" / "train.log"
    if not log.is_file():
        raise KPIError(f"{run}: logs/train.log is missing")
    return files, log


def load_events(files: list[Path]) -> dict[str, dict[int, tuple[float, float]]]:
    """tag -> {update: (wall time, value)} for the tags in WANTED, every point (no thinning)."""
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
    from tensorboard.util import tensor_util

    out: dict[str, dict[int, tuple[float, float]]] = {}
    for f in files:
        for ev in LegacyEventFileLoader(str(f)).Load():
            if not ev.HasField("summary"):
                continue
            for v in ev.summary.value:
                # exact names only: this also leaves out rsl-rl's "<tag>/time" series, which count seconds, not updates
                if v.tag not in WANTED:
                    continue
                if v.HasField("simple_value"):
                    x = float(v.simple_value)
                elif v.HasField("tensor"):
                    x = float(tensor_util.make_ndarray(v.tensor).item())
                else:
                    continue
                if not math.isfinite(x):                 # NaN means "not logged" further down: never let one in
                    raise KPIError(f"{f.name}: {v.tag} is {x} at update {ev.step} (a diverged run?)")
                series = out.setdefault(v.tag, {})
                if ev.step in series:
                    raise KPIError(f"{f.name}: update {ev.step} of {v.tag} is logged twice (a restarted run?)")
                series[ev.step] = (ev.wall_time, x)
    return out


def read_log(log: Path) -> tuple[int, int, bool]:
    """(updates N, steps per update, linear solve on the CPU) from train.log."""
    text = log.read_text(errors="replace")
    totals = [int(m) for m in TOTAL_STEPS.findall(text)]
    if not totals:
        raise KPIError(f"{log}: no 'Total steps' lines")
    per = totals[0]
    for i in range(1, len(totals)):
        if totals[i] <= totals[i - 1]:
            raise KPIError(f"{log}: 'Total steps' goes back at update {i} ({totals[i - 1]} -> {totals[i]}): a resumed "
                           "or restarted run is not supported")
    if totals[-1] != len(totals) * per:
        raise KPIError(f"{log}: last 'Total steps' {totals[-1]} != {len(totals)} updates x {per}")
    return len(totals), per, CPU_SOLVE in text


# ----------------------------------------------------------------------------------------------------- checks


def column(events: dict, name: str, n: int) -> tuple[np.ndarray, np.ndarray | None, str | None]:
    """(values over updates 0 .. n-1 with NaN where not logged, wall times, the tag used) of one signal."""
    tag = next((t for t in SIGNALS[name] if t in events), None)
    values = np.full(n, np.nan)
    if tag is None:
        if name in REQUIRED:
            raise KPIError(f"{' / '.join(SIGNALS[name])} is not logged: no time axis without it")
        return values, None, None
    series = events[tag]
    steps = sorted(series)
    first = steps[0] if name in LATE_START else 0
    if steps != list(range(first, n)):
        missing = sorted(set(range(first, n)) - set(steps))[:5]
        extra = sorted(set(steps) - set(range(first, n)))[:5]
        raise KPIError(f"{tag}: not logged once per update {first} .. {n - 1} (missing {missing}, outside {extra})")
    walls = np.full(n, np.nan)
    for s in steps:
        walls[s], values[s] = series[s]
    return values, walls, tag


def fall_windows(events: dict, n: int, window: int) -> tuple[list[tuple[int, float]], str | None]:
    """[(last update of a closed window, fall share)] and the tag used."""
    if FALL_SPARSE in events:
        series = events[FALL_SPARSE]
        ends = [k * window - 1 for k in range(1, n // window + 1)]
        if sorted(series) != ends:
            raise KPIError(f"{FALL_SPARSE}: expected one point at the end of every closed {window}-update window "
                           f"({ends[:3]} ...), got {sorted(series)[:3]} ...")
        return [(u, series[u][1]) for u in ends], FALL_SPARSE
    if FALL_HELD in events:
        series = events[FALL_HELD]
        if sorted(series) != list(range(n)):
            raise KPIError(f"{FALL_HELD}: not logged once per update 0 .. {n - 1}")
        out = []
        for k in range(1, n):
            u = k * window + 1                       # one update after the window's edge
            span = range(u, u + window - 2)          # [u, u + window - 3]: inside the next window, edge excluded
            if span[-1] > n - 1:
                break
            held = np.array([series[s][1] for s in span])
            if np.ptp(held) > 1e-6:
                raise KPIError(f"{FALL_HELD}: changes inside updates {span[0]} .. {span[-1]}: not a held "
                               f"{window}-update window")
            out.append((k * window - 1, series[u][1]))
        return out, FALL_HELD
    return [], None


def git_state() -> dict:
    """Commit of the repo this script lives in, and whether bench/ or its test changed since."""
    scope = ["bench/", "tests/test_training_kpis.py"]
    here = Path(__file__).resolve().parent

    def git(*a):
        return subprocess.run(["git", "-C", str(here), *a], capture_output=True, text=True, check=True).stdout.strip()

    try:
        top = git("rev-parse", "--show-toplevel")
        commit = git("rev-parse", "HEAD")
        changed = subprocess.run(["git", "-C", top, "status", "--porcelain", "--untracked-files=no", "--", *scope],
                                 capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "changed_since_commit": None, "changed_scope": scope}
    return {"commit": commit, "changed_since_commit": bool(changed), "changed_scope": scope}


# ----------------------------------------------------------------------------------------------------- one run


def read_run(path: Path, window: int, policy_dt: float) -> dict:
    files, log = find_inputs(path)
    n, per_update, cpu_solve = read_log(log)
    events = load_events(files)
    cols, tags, walls = {}, {}, None
    for name in SIGNALS:
        cols[name], w, tags[name] = column(events, name, n)
        if name == "learning_s":
            walls = w
    cols["episode_length"] = cols["episode_length"] * policy_dt
    ppo_s = np.cumsum(cols["collection_s"] + cols["learning_s"])
    falls, fall_tag = fall_windows(events, n, window)
    return {
        "label": path.name, "path": str(path.resolve()), "n": n, "steps_per_update": per_update,
        "cpu_solve": cpu_solve, "event_files": len(files),
        "update": np.arange(n), "total_steps": (np.arange(n) + 1) * per_update,
        "ppo_h": ppo_s / 3600.0, "clock_h": (walls - walls[0]) / 3600.0,
        "cols": cols, "tags": tags, "falls": falls, "fall_tag": fall_tag,
    }


# ----------------------------------------------------------------------------------------------------- writing


def fmt(x) -> str:
    return "" if isinstance(x, float) and math.isnan(x) else repr(float(x)) if isinstance(x, (float, np.floating)) else str(x)


def write_data(runs: list[dict], data: Path, args) -> None:
    data.mkdir(parents=True, exist_ok=True)
    with open(data / "signals.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "update", "total_steps", "ppo_hours", "clock_hours", *SIGNALS])
        for r in runs:
            for i in range(r["n"]):
                w.writerow([r["label"], i, int(r["total_steps"][i]), fmt(r["ppo_h"][i]), fmt(r["clock_h"][i]),
                            *(fmt(r["cols"][c][i]) for c in SIGNALS)])
    with open(data / "fall_windows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "window_last_update", "total_steps", "ppo_hours", "fall_share"])
        for r in runs:
            for u, v in r["falls"]:
                w.writerow([r["label"], u, int(r["total_steps"][u]), fmt(r["ppo_h"][u]), fmt(v)])
    meta = {
        "date": dt.date.today().isoformat(),
        **git_state(),
        "command": " ".join(["bench/training_kpis.py", *args.command]),
        "window_updates": args.window, "policy_dt_s": args.policy_dt,
        "runs": [{k: r[k] for k in ("label", "path", "n", "steps_per_update", "cpu_solve", "event_files")}
                 | {"tags": r["tags"], "fall_tag": r["fall_tag"]} for r in runs],
    }
    (data / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def style(ax, title: str, xlabel: str, ylabel: str = "") -> None:
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    ax.tick_params(labelsize=7, colors=MUTED)
    ax.grid(color=GRID, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def line(ax, x, y, colour, label, **kw) -> None:
    ok = ~np.isnan(y)                                  # every series is drawn without its gaps
    if ok.any():
        ax.plot(x[ok], y[ok], color=colour, label=label, linewidth=kw.pop("linewidth", 0.9), **kw)


def noisy(ax, x, y, colour, label, window: int) -> None:
    """A per-update signal: faint per update, bold as the mean over `window` updates (centred)."""
    ok = ~np.isnan(y)
    x, y = x[ok], y[ok]
    if y.size == 0:
        return
    ax.plot(x, y, color=colour, linewidth=0.4, alpha=0.25)
    if y.size >= window:
        mean = np.convolve(y, np.ones(window) / window, mode="valid")
        ax.plot(x[window // 2: window // 2 + mean.size], mean, color=colour, linewidth=1.2, label=label)
    else:
        ax.plot(x, y, color=colour, linewidth=1.2, label=label)


def save(fig, figures: Path, name: str, caption: str) -> None:
    fig.text(0.01, 0.005, caption, fontsize=7, color=MUTED, ha="left", va="bottom")
    fig.savefig(figures / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(figures / f"{name}.png", dpi=200)
    plt.close(fig)


def progress(runs, colours, figures: Path, xkey: str, xlabel: str, name: str, caption: str) -> None:
    """D1 / D2: reward, episode length, fall share, curriculum level over one x axis."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0.03, 1, 0.97))
    xs = lambda r: r["total_steps"] / 1e6 if xkey == "steps" else r[xkey]  # noqa: E731
    for r, c in zip(runs, colours):
        line(axes[0, 0], xs(r), r["cols"]["reward"], c, r["label"])
        line(axes[0, 1], xs(r), r["cols"]["episode_length"], c, r["label"])
        if r["falls"]:
            u = np.array([w[0] for w in r["falls"]])
            line(axes[1, 0], xs(r)[u], np.array([w[1] for w in r["falls"]]), c, r["label"], marker=".", markersize=2)
    style(axes[0, 0], "Mean reward (each run's own reward sum)", xlabel)
    style(axes[0, 1], "Mean episode length", xlabel, "s")
    style(axes[1, 0], "Fall share per 50-update window", xlabel, "falls / ended episodes")
    curriculum(axes[1, 1], runs, colours, xs, xlabel)
    axes[0, 0].legend(fontsize=7, frameon=False)
    save(fig, figures, name, caption)


def curriculum(ax, runs, colours, xs, xlabel) -> None:
    """Each run's curriculum level on its own y axis (the levels are different quantities)."""
    style(ax, "Curriculum level (own axis per run)", xlabel)
    for k, (r, c) in enumerate(zip(runs, colours)):
        a = ax if k == 0 else ax.twinx()
        if k > 1:
            a.spines["right"].set_position(("axes", 1 + 0.15 * (k - 1)))
        tag = r["tags"]["curriculum"]
        line(a, xs(r), r["cols"]["curriculum"], c, r["label"])
        a.set_ylabel(f"{r['label']}: {tag.split('/')[-1] if tag else 'not logged'}", fontsize=7, color=c)
        a.tick_params(labelsize=7, colors=c)


def draw(runs: list[dict], figures: Path, window: int) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    colours = [PALETTE[i % len(PALETTE)] for i in range(len(runs))]
    steps = "environment steps (millions)"
    progress(runs, colours, figures, "steps", steps, "D1",
             f"D1 Training progress vs environment steps, from the training logs. {CAPTION}")
    progress(runs, colours, figures, "ppo_h", "training time (PPO loop: collection + learning), hours", "D2",
             f"D2 Training progress vs training time. {CAPTION}")

    panels = (("action_std", "Action noise (policy std)", False), ("entropy", "Entropy", False),
              ("learning_rate", "Learning rate (KL-adapted)", True), ("value_loss", "Value loss", True),
              ("surrogate_loss", "Surrogate loss", False), ("grad_actor", "Actor gradient size (before clip)", True),
              ("grad_critic", "Critic gradient size (before clip)", True),
              ("clip_actor", "Actor: share of clipped minibatches", False),
              ("clip_critic", "Critic: share of clipped minibatches", False))
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0.03, 1, 0.97))
    for ax, (col, title, log) in zip(axes.flat, panels):
        for r, c in zip(runs, colours):
            noisy(ax, r["total_steps"] / 1e6, r["cols"][col], c, r["label"], window)
        style(ax, title, steps)
        if log:
            ax.set_yscale("log")
    axes[0, 0].legend(fontsize=7, frameon=False)
    save(fig, figures, "D3", f"D3 PPO signals from the training logs: faint per update, bold the mean over {window} "
                             f"updates. {CAPTION}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95))
    for r, c in zip(runs, colours):
        x = r["total_steps"] / 1e6
        line(axes[0], x, r["cols"]["fps"], c, r["label"], linewidth=0.5)       # per update: the video dips show
        line(axes[1], x, r["cols"]["collection_s"], c, f"{r['label']}: collection", linewidth=0.7)
        line(axes[1], x, r["cols"]["learning_s"], c, f"{r['label']}: learning", linewidth=0.7, linestyle=":")
    style(axes[0], "Steps per second, per update", steps, "steps/s")
    style(axes[1], "Time per update", steps, "s")
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].legend(fontsize=7, frameon=False)
    save(fig, figures, "D4", f"D4 Compute per update, from the training logs. {CAPTION}")


def last(values: np.ndarray, digits: int = 4) -> str:
    ok = values[~np.isnan(values)]
    return f"{ok[-1]:.{digits}g}" if ok.size else "not logged"


def table(runs: list[dict], figures: Path) -> None:
    """T1: totals and the last value of each D1 signal, one column per run."""
    rows = [
        ("Updates", lambda r: f"{r['n']:,}"),
        ("Environment steps", lambda r: f"{int(r['total_steps'][-1]):,}"),
        ("Steps per update", lambda r: f"{r['steps_per_update']:,}"),
        ("PPO-loop hours (collection + learning)", lambda r: f"{r['ppo_h'][-1]:.2f}"),
        ("Clock hours (first to last update)", lambda r: f"{r['clock_h'][-1]:.2f}"),
        ("Clock minus PPO-loop hours", lambda r: f"{r['clock_h'][-1] - r['ppo_h'][-1]:.2f}"),
        ("Steps/s (steps / PPO-loop seconds)", lambda r: f"{r['total_steps'][-1] / (r['ppo_h'][-1] * 3600):,.0f}"),
        ("Linear solve on CPU", lambda r: "yes" if r["cpu_solve"] else "no"),
        ("Last mean reward (own reward sum)", lambda r: last(r["cols"]["reward"])),
        ("Last mean episode length (s)", lambda r: last(r["cols"]["episode_length"], 3)),
        ("Fall share, last closed window", lambda r: f"{r['falls'][-1][1]:.4f} (update {r['falls'][-1][0]})"
         if r["falls"] else "not logged"),
        ("Last curriculum level", lambda r: f"{last(r['cols']['curriculum'], 3)} ({r['tags']['curriculum']})"
         if r["tags"]["curriculum"] else "not logged"),
    ]
    head = "| | " + " | ".join(r["label"] for r in runs) + " |"
    lines = ["# T1 Training totals", "", head, "|---" * (len(runs) + 1) + "|"]
    lines += [f"| {name} | " + " | ".join(get(r) for r in runs) + " |" for name, get in rows]
    missing = [f"{r['label']}: {name}" for r in runs for name in SIGNALS if r["tags"][name] is None]
    lines += ["", "Not logged: " + (", ".join(missing) if missing else "none") + ".", "", CAPTION, ""]
    (figures / "T1.md").write_text("\n".join(lines))


# ----------------------------------------------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run folders (runs/<run>/ + logs/train.log), in colour order")
    ap.add_argument("--out", required=True, type=Path, help="the analysis folder (gets data/ and figures/)")
    ap.add_argument("--window", type=int, default=50, help="curriculum window in updates (both runs: 50)")
    ap.add_argument("--policy-dt", type=float, default=0.02, help="seconds per policy step (both runs: 50 Hz)")
    argv = sys.argv[1:] if argv is None else [str(a) for a in argv]
    args = ap.parse_args(argv)
    args.command = [f'"{a}"' if " " in a else a for a in argv]
    if len(args.runs) < 2:
        ap.error("give at least two run folders")
    if args.window < 3:
        ap.error("--window must be at least 3 updates")  # a held fall share is read inside the window, edges excluded
    try:
        runs = [read_run(p, args.window, args.policy_dt) for p in args.runs]
    except KPIError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    write_data(runs, args.out / "data", args)
    draw(runs, args.out / "figures", args.window)
    table(runs, args.out / "figures")
    print(f"wrote {args.out}/data and {args.out}/figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
