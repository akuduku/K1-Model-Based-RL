"""The trainer of the thesis method (mbrl/grad/train.py) for walking (roadmap W5) and the arm raise (A1): it runs,
writes the file the robot loads, its curriculum follows its rule, and standing is unchanged."""

import json
import sys
from argparse import Namespace

import numpy as np
import pytest
import torch

from mbrl.grad import train
from mbrl.mpc.nets import MLP

from ph_k1 import servo  # noqa: E402  (mbrl puts Full Body on the path)

# numbers recorded on the motor profile k1_skill_cfg (before 4 Dec 2026): repeat them with that profile
RECORDED_PROFILE = pytest.mark.skipif(servo.PROFILE != "k1_skill_cfg", reason="recorded with the motor profile "
                                      "k1_skill_cfg: run with PH_K1_MOTOR_PROFILE=k1_skill_cfg")

torch.set_num_threads(1)


def run_main(monkeypatch, tmp_path, *args):
    monkeypatch.setattr(sys, "argv", ["train", "--no-wandb", "--threads", "1", "--save-every-min", "0",
                                      "--log-root", str(tmp_path), *args])
    train.main()


def test_walking_writes_the_policy_file_the_robot_loads(monkeypatch, tmp_path):
    from rl.walk import contract as C
    from rl.walk.export import bin_policy, read_bin

    run_main(monkeypatch, tmp_path, "--task", "walk", "--robots", "3", "--steps", "3", "--iterations", "2",
             "--eval-robots", "0", "--run-name", "w")
    out = tmp_path / "w"
    config = json.loads((out / "config.json").read_text())
    assert config["task"] == "walk" and config["term2"] == "weights" and config["episode_s"] == 20.0
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(r["Curriculum/command_scale"] == 0.25 for r in rows)
    assert all(np.isfinite(r[f"Walk/{k}"]) for r in rows for k in ("speed_error", "requested_speed", "feet_air", "slip_speed"))
    # what W&B shows besides: the derivative through the pH model, the Hamiltonian, every reward term, the network
    r = rows[-1]
    for k in ("Gradient/action_first_step", "Gradient/costate_q_start", "Gradient/costate_p_end",
              "Energy/supplied_W", "Energy/copper_W", "Energy/H_total_J", "Energy/Hd_total_J", "Energy/unbooked_W",
              "Reward/track_linear_velocity", "Reward/(differentiated)", "Learn/action_change", "Train/episodes"):
        assert np.isfinite(r[k]), k
    assert r["Reward/(differentiated)"] == pytest.approx(sum(r[f"Reward/{k}"] for k in train_terms()), rel=1e-6)
    ck = torch.load(out / "model_2.pt", map_location="cpu", weights_only=False)
    assert ck["infos"]["task"] == "walk" and ck["infos"]["command_scale"] == 0.25
    assert len(ck["infos"]["term2_weights"]) == 14                     # the 14 state terms of walking
    policy = MLP(C.OBS_DIM, C.NJ).double()
    policy.load_state_dict({k: v.double() for k, v in ck["actor_state_dict"].items()})
    obs = torch.randn(32, C.OBS_DIM, dtype=torch.float64)
    with torch.no_grad():
        want = policy(obs).numpy()
    got = bin_policy(read_bin(out / "deploy_2.bin"))(obs.numpy())     # the firmware's forward pass on the file
    assert np.abs(got - want).max() < 1e-5


def train_terms():
    """The walk task's terms with a derivative: what the learner differentiates."""
    from rl.walk.task import COUNTS, REWARDS

    return [k for k in REWARDS if k not in COUNTS]


def test_the_gradient_figure_of_a_window(tmp_path):
    """The figure W&B gets with every evaluation, from a real window: the action gradient per step and the co-state."""
    from types import SimpleNamespace

    from mbrl.grad.figures import gradient_figure
    from mbrl.grad.walk_env import GradWalk
    from rl.walk import contract as C

    torch.manual_seed(1)
    env = GradWalk(3, seed=4, command=(0.5, 0.0, 0.0))
    args = SimpleNamespace(steps=3, clip=3.0, action_noise=0.05, gamma=0.99, terminal_seconds=1.0, terminal_kinetic=0.0,
                           fall_weight=1.0)
    w = train.window(env, MLP(C.OBS_DIM, C.NJ, last_scale=0.5).double(), args)
    trace = w["trace"]
    assert len(trace["g"]) == 3 and all(len(trace[k]) == 4 for k in ("q", "p", "flux"))
    assert all(lo <= mid <= hi for lo, mid, hi in trace["g"] + trace["q"] + trace["p"])
    assert trace["flux"][-1][1] == 0.0 and trace["flux"][0][1] > 0.0      # term 2 does not read the coils; step 1 does
    assert gradient_figure(trace, tmp_path / "g.png", 0.02, title="test").stat().st_size > 10_000


def args_(**kw):
    return Namespace(**{"command_scale_max": 1.0, "command_scale_step": 0.05, "curriculum_updates": 3,
                        "curriculum_falls": 0.002, "curriculum_error": 0.3, **kw})


def test_the_curriculum_rises_stops_and_never_falls():
    good, falls, slow = (0.0, 0.05, 0.25), (0.01, 0.05, 0.25), (0.0, 0.2, 0.25)   # (fell, speed error, requested)
    a = args_()
    assert train.next_command_scale(0.25, [good] * 2, a) == 0.25        # not enough updates yet
    assert train.next_command_scale(0.25, [good] * 3, a) == 0.30        # rarely falls, follows: one step up
    assert train.next_command_scale(0.25, [good, good, falls], a) == 0.25        # 0.33 % of robot-windows fell
    assert train.next_command_scale(0.25, [good, good, slow], a) == 0.25         # mean error 0.1 > 0.3 x 0.25
    assert train.next_command_scale(0.98, [good] * 3, a) == 1.0         # stops at its maximum
    assert train.next_command_scale(1.0, [good] * 3, a) == 1.0
    worse = [(0.5, 1.0, 0.25)] * 3
    assert train.next_command_scale(0.6, worse, a) == 0.6               # never goes down


def test_the_curriculum_survives_a_resume(monkeypatch, tmp_path):
    common = ("--task", "walk", "--robots", "3", "--steps", "2", "--eval-robots", "0", "--curriculum-updates", "1000")
    run_main(monkeypatch, tmp_path, *common, "--iterations", "1", "--command-scale", "0.6", "--run-name", "a")
    run_main(monkeypatch, tmp_path, *common, "--iterations", "2", "--resume", str(tmp_path / "a" / "model_1.pt"),
             "--run-name", "b")                                         # --command-scale left at its default 0.25
    rows = [json.loads(line) for line in (tmp_path / "b" / "metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in rows] == [2] and rows[0]["Curriculum/command_scale"] == 0.6
    assert torch.load(tmp_path / "b" / "model_2.pt", weights_only=False)["infos"]["command_scale"] == 0.6


@RECORDED_PROFILE
def test_walking_is_unchanged_without_the_stand_in(monkeypatch, tmp_path):
    """The numbers of 2 updates of walking (3 robots, window 3, seed 3), recorded with the trainer of W5 (19 Nov 2026,
    commit 7b0e185): --air-time-smooth 0 (the default) repeats W5."""
    run_main(monkeypatch, tmp_path, "--task", "walk", "--robots", "3", "--steps", "3", "--iterations", "2",
             "--eval-robots", "0", "--seed", "3", "--run-name", "w")
    rows = [json.loads(line) for line in (tmp_path / "w" / "metrics.jsonl").read_text().splitlines()]
    then = [{"Grad/objective": -6.4849755716350375, "Grad/reward_step": 0.06700101111079484,
             "Grad/grad_median": 0.0024311897838706557, "Grad/term2": 6.88934815457732,
             "Learn/fit_loss": 0.0012589806253545384, "Value/s_upright": 0.9878562186811501},
            {"Grad/objective": -7.17464438297427, "Grad/reward_step": 0.03676427431113029,
             "Grad/grad_median": 0.23264803137648318, "Grad/term2": 7.506955932462065,
             "Learn/fit_loss": 0.001274506759290844, "Value/s_upright": 0.9358444073241114}]
    for row, want in zip(rows, then):
        for k, v in want.items():
            assert row[k] == pytest.approx(v, rel=1e-9, abs=1e-15), k
    assert "Reward/air_time_smooth" not in rows[0]


def test_the_stand_in_reaches_the_learner(monkeypatch, tmp_path):
    """--air-time-smooth w: the stand-in is differentiated and logged; the full reward stays Eric's terms."""
    run_main(monkeypatch, tmp_path, "--task", "walk", "--robots", "3", "--steps", "3", "--iterations", "1",
             "--eval-robots", "0", "--air-time-smooth", "0.1", "--run-name", "a")
    assert json.loads((tmp_path / "a" / "config.json").read_text())["air_time_smooth"] == 0.1
    r = json.loads((tmp_path / "a" / "metrics.jsonl").read_text().splitlines()[0])
    assert np.isfinite(r["Reward/air_time_smooth"])
    assert r["Reward/(differentiated)"] == pytest.approx(sum(r[f"Reward/{k}"] for k in train_terms())
                                                         + r["Reward/air_time_smooth"], rel=1e-6)


def test_the_clock_reaches_the_learner(monkeypatch, tmp_path):
    """--gait-clock w: 77 inputs (the clock after the 75), the clock's reward differentiated and logged; the full
    reward stays Eric's terms."""
    run_main(monkeypatch, tmp_path, "--task", "walk", "--robots", "3", "--steps", "3", "--iterations", "1",
             "--eval-robots", "0", "--gait-clock", "1.0", "--run-name", "c")
    assert json.loads((tmp_path / "c" / "config.json").read_text())["gait_clock"] == 1.0
    r = json.loads((tmp_path / "c" / "metrics.jsonl").read_text().splitlines()[0])
    assert np.isfinite(r["Reward/gait_clock"]) and r["Reward/gait_clock"] > 0
    assert r["Reward/(differentiated)"] == pytest.approx(sum(r[f"Reward/{k}"] for k in train_terms())
                                                         + r["Reward/gait_clock"], rel=1e-6)
    import torch
    actor = torch.load(tmp_path / "c" / "model_1.pt", map_location="cpu", weights_only=False)["actor_state_dict"]
    first = next(v for k, v in actor.items() if k.endswith("weight"))
    assert first.shape[1] == 77                                          # the network takes the clock


def test_a_clock_run_is_evaluated_exported_and_runs_in_mujoco(monkeypatch, tmp_path, capsys):
    """A --gait-clock run: the final evaluation on the C++ plant feeds 77 inputs, the export writes the walk_clock
    agent's file (77 -> 22), and the firmware's loop in MuJoCo runs it with its own clock."""
    run_main(monkeypatch, tmp_path, "--task", "walk", "--robots", "3", "--steps", "3", "--iterations", "1",
             "--eval-robots", "2", "--gait-clock", "1.0", "--run-name", "e")
    out = capsys.readouterr().out
    assert "[eval] failed" not in out and "[export] failed" not in out
    done = [line for line in out.splitlines() if "done after iteration 1" in line]
    assert done and " fell " in done[0] and " stood_s " in done[0]       # the evaluation's numbers
    deploy = tmp_path / "e" / "deploy_1.bin"
    assert deploy.exists()
    from ph_k1.model import load_k1
    from rl.walk.backends import MuJoCoBackend, Walker, load_walk_policy

    walker = Walker(MuJoCoBackend(load_k1()), load_walk_policy(deploy, 77), clock=True)
    from rl.walk import contract as C
    twist, want = np.zeros(3), (0.5, 0.0, 0.0)          # the firmware ramps the request: the clock starts past 0.2
    for _ in range(15):
        walker.tick(want)
        twist = C.ramp_twist(twist, np.array(want))
    assert walker.clock_steps == 15 - 6 and np.hypot(twist[0], twist[1]) > 0.2   # on from the 7th step (0.21 m/s)


def test_stand_only_walk_requests_nothing_and_evaluates_the_stand(monkeypatch, tmp_path, capsys):
    """--stand-only: the walk task with every request (0, 0, 0) and no curriculum; the in-run evaluation is the stand
    request alone (20 s episodes in the walk world)."""
    run_main(monkeypatch, tmp_path, "--task", "walk", "--robots", "3", "--steps", "3", "--iterations", "1",
             "--eval-robots", "2", "--stand-only", "--run-name", "so")
    cfg = json.loads((tmp_path / "so" / "config.json").read_text())
    assert cfg["stand_only"] and cfg["command_scale"] == 0.0 and cfg["command_scale_max"] == 0.0
    r = json.loads((tmp_path / "so" / "metrics.jsonl").read_text().splitlines()[0])
    assert r["Walk/requested_speed"] == 0.0 and r["Curriculum/command_scale"] == 0.0
    assert 0.0 <= r["Walk/tilt_deg"] < 90.0 and r["Cost/hours"] > 0.0          # tilt and wall-clock hours are logged
    out = capsys.readouterr().out
    assert "[eval] failed" not in out
    done = [line for line in out.splitlines() if "done after iteration 1" in line]
    assert done and " fell " in done[0]
    evaluator = []
    from rl.walk import evaluate as E

    monkeypatch.setattr(E.WalkEval, "__call__", lambda self, policy, it=0: evaluator.append(self) or {})
    run_main(monkeypatch, tmp_path, "--task", "walk", "--robots", "3", "--steps", "2", "--iterations", "1",
             "--eval-robots", "2", "--stand-only", "--run-name", "so2")
    assert evaluator[0].commands == ((0.0, 0.0, 0.0),) and evaluator[0].seconds == 20.0


@RECORDED_PROFILE
def test_standing_is_unchanged_by_walking(monkeypatch, tmp_path):
    """The numbers of 2 updates of standing (4 robots, window 4, seed 3, learned term-2 weights), recorded with the
    trainer as it was before walking was added (19 Nov 2026, commit e91df64)."""
    run_main(monkeypatch, tmp_path, "--robots", "4", "--steps", "4", "--iterations", "2", "--eval-robots", "0",
             "--seed", "3", "--term2", "weights", "--run-name", "s")
    rows = [json.loads(line) for line in (tmp_path / "s" / "metrics.jsonl").read_text().splitlines()]
    then = [{"Grad/objective": -0.07744921025261876, "Grad/reward_step": -0.0035191038031258826,
             "Grad/grad_median": 0.001892035895827536, "Grad/term2": 0.06616440536428819,
             "Learn/fit_loss": 0.0015360866467552632, "Value/s_orientation": 0.9807661254838794},
            {"Grad/objective": -0.06823180291006276, "Grad/reward_step": -0.0021606219137352113,
             "Grad/grad_median": 0.004696941877725274, "Grad/term2": 0.06216431976644638,
             "Learn/fit_loss": 0.001634123622766003, "Value/s_orientation": 0.9688295663430034}]
    for row, want in zip(rows, then):
        for k, v in want.items():
            assert row[k] == pytest.approx(v, rel=1e-9, abs=1e-15), k
    assert "Curriculum/command_scale" not in rows[0] and "Grad/speed_error" not in rows[0]


REPO = __import__("pathlib").Path(__file__).resolve().parents[1]
ARM_START = ("--task", "arm", "--init-from", str(REPO / "policies" / "grad-stand-v1c_80.pt"),
             "--arm-spreads", str(REPO / "steps" / "A1_spreads.json"), "--freeze-normalizer")


def test_the_arm_runs_from_the_stand_policy_and_writes_a_73_input_file(monkeypatch, tmp_path, capsys):
    """A1's path in and out of training (review finding B2): the stand policy widened to 73 inputs, two updates with
    the start and the final evaluation on the C++ plant (one request in 5 s), the checkpoint and the 73 -> 22 policy
    file, --strict on.  The stop guard looks at updates 5 and 20 only, so it cannot end this run."""
    from rl.arm import contract as AC
    from rl.arm.export import bin_policy, read_bin

    run_main(monkeypatch, tmp_path, *ARM_START, "--strict", "--stop-guard", "--robots", "2", "--steps", "3",
             "--iterations", "2", "--eval-robots", "2", "--eval-seconds", "5", "--run-name", "a")
    out = capsys.readouterr().out
    assert "[eval] failed" not in out and "[export] failed" not in out
    run = tmp_path / "a"
    assert json.loads((run / "config.json").read_text())["task"] == "arm"
    start = json.loads((run / "start_eval.json").read_text())        # the stand guard's reference (--stop-guard)
    assert all(np.isfinite(start[k]) for k in ("Arm/guard_falls", "Arm/guard_W", "Arm/hold_error_deg"))
    assert start["Arm/hold_error_deg"] > 60.0                          # the start policy ignores the request
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    for k in ("Arm/request_share", "Energy/shoulder_copper_J", "Energy/arm_height_J", "Cost/start_iteration"):
        assert np.isfinite(rows[-1][k]), k
    ck = torch.load(run / "model_2.pt", map_location="cpu", weights_only=False)
    assert ck["infos"]["task"] == "arm" and ck["infos"]["init_from"].endswith("grad-stand-v1c_80.pt")
    policy = MLP(AC.OBS_DIM, AC.NUM_ACTIONS).double()
    policy.load_state_dict({k: v.double() for k, v in ck["actor_state_dict"].items()})
    obs = torch.randn(32, AC.OBS_DIM, dtype=torch.float64)
    with torch.no_grad():
        want = policy(obs).numpy()
    got = bin_policy(read_bin(run / "deploy_2.bin"))(obs.numpy())
    assert got.shape == (32, 22) and np.abs(got - want).max() < 1e-5


def test_strict_turns_a_failed_export_into_a_stop(monkeypatch, tmp_path, capsys):
    import rl.arm.export

    def broken(*_a, **_k):
        raise RuntimeError("forced export failure")

    monkeypatch.setattr(rl.arm.export, "export_bin", broken)
    args = (*ARM_START, "--robots", "2", "--steps", "2", "--iterations", "1", "--eval-robots", "0")
    with pytest.raises(RuntimeError, match="forced export failure"):
        run_main(monkeypatch, tmp_path, *args, "--strict", "--run-name", "s")
    capsys.readouterr()
    run_main(monkeypatch, tmp_path, *args, "--run-name", "n")             # without --strict: printed, run goes on
    assert "[export] failed: RuntimeError: forced export failure" in capsys.readouterr().out
