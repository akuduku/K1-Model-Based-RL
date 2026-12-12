"""bench/training_kpis.py on small synthetic run folders written with torch's SummaryWriter."""

import csv
import json
import math
import sys
from pathlib import Path

import pytest

pytest.importorskip("tensorboard")
from torch.utils.tensorboard import SummaryWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import training_kpis as K  # noqa: E402

PER = 100          # steps per update in the synthetic logs
W = 5              # curriculum window (updates) in the synthetic runs

PH_TAGS = {"Grad/actor/total": 1.5, "Grad/actor/clip_share": 0.25}
TEAM_TAGS = {"Grad/actor_norm_mean": 1.5, "Grad/actor_clipped_share": 0.25}


def make_run(root: Path, name: str, n: int = 3, tags: dict | None = None, train_from: int = 0, fall=None,
             log: str | None = None, cpu_solve: bool = False, skip: tuple = (), files: int = 1,
             events_from: int = 0) -> Path:
    """A run folder with n updates: collection 2 s + learning 1 s per update, wall time 1000 + 10 u.
    The log always has all n updates; the events start at events_from."""
    run = root / name
    ev = run / "runs" / name
    ev.mkdir(parents=True)
    (run / "logs").mkdir()
    chunks = [range(events_from + i, n, files) for i in range(files)]
    for chunk in chunks:
        w = SummaryWriter(str(ev))
        for u in chunk:
            t = 1000.0 + 10.0 * u
            scalars = {"Perf/collection_time": 2.0, "Perf/learning_time": 1.0, "Perf/total_fps": 33.3,
                       "Policy/mean_std": 1.0 - 0.1 * u, **(tags or PH_TAGS)}
            if u >= train_from:
                scalars |= {"Train/mean_reward": float(u), "Train/mean_episode_length": 50.0 * (u + 1),
                            "Train/mean_reward/time": 7.0}
            for tag, v in scalars.items():
                if tag in skip and u == 1:
                    continue
                # rsl-rl's /time series are stepped in seconds: step 500 is no update
                w.add_scalar(tag, v, 500 if tag.endswith("/time") else u, walltime=t)
            if fall is not None and (v := fall(u)) is not None:
                w.add_scalar(fall.tag, v, u, walltime=t)
        w.close()
    text = log if log is not None else "".join(f"   Total steps: {(u + 1) * PER} \n" for u in range(n))
    if cpu_solve:
        text = "[ph_k1] batched solve failed on the GPU (x): solving on the CPU from now on\n" + text
    (run / "logs" / "train.log").write_text(text)
    return run


def sparse_fall(u):
    return 0.5 if u % W == W - 1 else None


sparse_fall.tag = K.FALL_SPARSE


def held_fall(n_slip_from: int, mixed_after_slip: bool = False):
    """The team's held series: 0.0 before the first window, a mixed value at the window edge, the window's value
    held after it.  From update n_slip_from on, the edge slips by one update: a clean change at u % W == 0 (as near
    7800), or with mixed_after_slip a mixed value there and the clean one only from u % W == 1."""
    def value(u):
        k = (u + 1) // W if u < n_slip_from else u // W       # windows closed so far
        if u < n_slip_from and u % W == W - 1 and k >= 1:      # the mixed update at the edge
            return 0.1 * (k - 1) + 0.01
        if mixed_after_slip and u >= n_slip_from and u % W == 0:
            return 0.1 * (k - 1) + 0.01
        return 0.1 * k if k >= 1 else 0.0
    value.tag = K.FALL_HELD
    return value


def read(run, **kw):
    return K.read_run(run, kw.get("window", W), 0.02)


# ----------------------------------------------------------------------------------------------- reading


def test_tag_spellings_map_to_the_same_columns_and_time_tags_are_ignored(tmp_path):
    run = make_run(tmp_path, "a", tags=PH_TAGS)
    events = K.load_events(K.find_inputs(run)[0])
    assert "Train/mean_reward/time" not in events and sorted(events["Train/mean_reward"]) == [0, 1, 2]
    a = read(run)
    b = read(make_run(tmp_path, "b", tags=TEAM_TAGS))
    for r in (a, b):
        assert r["cols"]["grad_actor"].tolist() == [1.5] * 3
        assert r["cols"]["clip_actor"].tolist() == [0.25] * 3
        assert r["cols"]["reward"].tolist() == [0.0, 1.0, 2.0]          # not the /time tag's 7.0
    assert a["tags"]["grad_actor"] == "Grad/actor/total" and b["tags"]["grad_actor"] == "Grad/actor_norm_mean"


def test_episode_length_in_seconds_and_missing_tag_not_logged(tmp_path):
    r = read(make_run(tmp_path, "a"))
    assert r["cols"]["episode_length"].tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert r["tags"]["entropy"] is None and all(math.isnan(v) for v in r["cols"]["entropy"])


def test_time_kpis_exact(tmp_path):
    r = read(make_run(tmp_path, "a"))
    assert r["ppo_h"].tolist() == pytest.approx([3 / 3600, 6 / 3600, 9 / 3600])
    assert r["clock_h"].tolist() == pytest.approx([0.0, 10 / 3600, 20 / 3600])
    assert r["total_steps"].tolist() == [100, 200, 300]
    assert r["total_steps"][-1] / (r["ppo_h"][-1] * 3600) == pytest.approx(300 / 9)


def test_log_steps_per_update_and_cpu_solve_flag(tmp_path):
    assert read(make_run(tmp_path, "a", cpu_solve=True))["cpu_solve"] is True
    r = read(make_run(tmp_path, "b"))
    assert r["cpu_solve"] is False and r["steps_per_update"] == PER


def test_train_signals_may_start_late(tmp_path):
    r = read(make_run(tmp_path, "a", train_from=1))
    assert math.isnan(r["cols"]["reward"][0]) and r["cols"]["reward"][1:].tolist() == [1.0, 2.0]


def test_events_spread_over_several_files_merge(tmp_path):
    r = read(make_run(tmp_path, "a", n=4, files=2))
    assert r["cols"]["action_std"].tolist() == pytest.approx([1.0, 0.9, 0.8, 0.7])


# ----------------------------------------------------------------------------------------------- fall share


def test_sparse_fall_share_keeps_its_points(tmp_path):
    r = read(make_run(tmp_path, "a", n=12, fall=sparse_fall))
    assert r["falls"] == [(4, 0.5), (9, 0.5)] and r["fall_tag"] == K.FALL_SPARSE


def test_sparse_fall_share_off_the_window_end_fails(tmp_path):
    def off(u):
        return 0.5 if u in (3, 9) else None
    off.tag = K.FALL_SPARSE
    with pytest.raises(K.KPIError, match="end of every closed"):
        read(make_run(tmp_path, "a", n=12, fall=off))


@pytest.mark.parametrize("slip_from, mixed_after_slip", [(10_000, False), (12, False), (12, True)])
def test_held_fall_share_one_value_per_window(tmp_path, slip_from, mixed_after_slip):
    r = read(make_run(tmp_path, "a", n=30, fall=held_fall(slip_from, mixed_after_slip)))
    # windows end at 4, 9, 14, 19, 24; the one ending at 24 is read at 26 and needs 26..28: n = 30 is enough
    assert [u for u, _ in r["falls"]] == [4, 9, 14, 19, 24]
    assert [v for _, v in r["falls"]] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])   # no 0.0, no mixed values


def test_held_fall_share_changing_inside_a_window_fails(tmp_path):
    base = held_fall(10_000)

    def bad(u):
        return base(u) + (0.05 if u == 7 else 0.0)
    bad.tag = K.FALL_HELD
    with pytest.raises(K.KPIError, match="changes inside"):
        read(make_run(tmp_path, "a", n=30, fall=bad))


# ----------------------------------------------------------------------------------------------- errors


def test_missing_train_log_fails(tmp_path):
    run = make_run(tmp_path, "a")
    (run / "logs" / "train.log").unlink()
    with pytest.raises(K.KPIError, match="train.log is missing"):
        read(run)


def test_no_event_files_fails(tmp_path):
    run = make_run(tmp_path, "a")
    for f in (run / "runs" / "a").glob("events.out.tfevents.*"):
        f.unlink()
    with pytest.raises(K.KPIError, match="no events"):
        read(run)


def test_total_steps_going_back_fails(tmp_path):
    log = "".join(f"   Total steps: {s} \n" for s in (100, 200, 100))
    with pytest.raises(K.KPIError, match="goes back"):
        read(make_run(tmp_path, "a", log=log))


def test_resumed_run_events_starting_late_fail(tmp_path):
    with pytest.raises(K.KPIError, match="Policy/mean_std.*missing \\[0\\]"):     # only Train/* may start late
        read(make_run(tmp_path, "a", n=4, events_from=1))


def test_log_longer_than_the_events_fails(tmp_path):
    run = make_run(tmp_path, "a", n=4)
    (run / "logs" / "train.log").write_text("".join(f"   Total steps: {(u + 1) * PER} \n" for u in range(5)))
    with pytest.raises(K.KPIError, match="once per update"):
        read(run)                                     # the log has 5 updates, the events only 4


def test_hole_in_a_per_update_signal_fails(tmp_path):
    with pytest.raises(K.KPIError, match="missing \\[1\\]"):
        read(make_run(tmp_path, "a", skip=("Policy/mean_std",)))


def test_hole_in_train_after_its_first_point_fails(tmp_path):
    with pytest.raises(K.KPIError, match="Train/mean_reward"):
        read(make_run(tmp_path, "a", skip=("Train/mean_reward",)))


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_value_fails(tmp_path, value):
    with pytest.raises(K.KPIError, match="Loss/value is (nan|inf) at update 0"):
        read(make_run(tmp_path, "a", tags={**PH_TAGS, "Loss/value": value}))


def test_duplicate_update_fails(tmp_path):
    run = make_run(tmp_path, "a")
    w = SummaryWriter(str(run / "runs" / "a"))
    w.add_scalar("Policy/mean_std", 0.5, 1, walltime=2000.0)
    w.close()
    with pytest.raises(K.KPIError, match="logged twice"):
        read(run)


def test_missing_time_signal_fails(tmp_path):
    with pytest.raises(K.KPIError, match="no time axis"):
        read(_without_learning_time(tmp_path))


def _without_learning_time(tmp_path):
    run = tmp_path / "x"
    ev = run / "runs" / "x"
    ev.mkdir(parents=True)
    (run / "logs").mkdir()
    w = SummaryWriter(str(ev))
    for u in range(3):
        w.add_scalar("Perf/collection_time", 2.0, u, walltime=1000.0 + u)
    w.close()
    (run / "logs" / "train.log").write_text("".join(f"Total steps: {(u + 1) * PER}\n" for u in range(3)))
    return run


@pytest.mark.parametrize("window", [0, 2])
def test_too_small_window_is_refused(tmp_path, capsys, window):
    with pytest.raises(SystemExit):
        K.main(["a", "b", "--out", str(tmp_path / "out"), "--window", str(window)])
    assert "--window must be at least 3" in capsys.readouterr().err


# ----------------------------------------------------------------------------------------------- outputs


def test_outputs(tmp_path):
    a = make_run(tmp_path, "0_walk-ph-x", n=12, tags=PH_TAGS, fall=sparse_fall, cpu_solve=True)
    b = make_run(tmp_path, "0_walk-mujoco-x", n=12, tags=TEAM_TAGS, fall=held_fall(10_000))
    out = tmp_path / "analysis"
    assert K.main([str(a), str(b), "--out", str(out), "--window", str(W)]) == 0
    with open(out / "data" / "signals.csv") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["run", "update", "total_steps", "ppo_hours", "clock_hours", *K.SIGNALS]
    assert len(rows) == 24 and rows[0]["entropy"] == ""
    with open(out / "data" / "fall_windows.csv") as f:
        assert len(list(csv.DictReader(f))) == 2 + 1      # sparse: 4, 9; held: 4 (9 needs 11..13)
    meta = json.loads((out / "data" / "meta.json").read_text())
    assert {"date", "commit", "changed_since_commit", "changed_scope", "command", "runs"} <= set(meta)
    assert meta["runs"][0]["cpu_solve"] is True and meta["runs"][1]["cpu_solve"] is False
    for name in ("D1", "D2", "D3", "D4"):
        for ext in ("pdf", "png"):
            assert (out / "figures" / f"{name}.{ext}").stat().st_size > 0
    t1 = (out / "figures" / "T1.md").read_text()
    assert "| Linear solve on CPU | yes | no |" in t1
    # 12 updates: 36 s of PPO loop, 110 s on the clock, 1,200 steps
    assert "| PPO-loop hours (collection + learning) | 0.01 | 0.01 |" in t1
    assert "| Clock hours (first to last update) | 0.03 | 0.03 |" in t1
    assert "| Clock minus PPO-loop hours | 0.02 | 0.02 |" in t1
    assert "| Steps/s (steps / PPO-loop seconds) | 33 | 33 |" in t1
    assert "Not logged:" in t1 and "0_walk-ph-x: entropy" in t1
