"""A1 on the differentiable plant (mbrl/grad/arm_env.py) and the warm start (mbrl/grad/warm.py)."""

from types import SimpleNamespace

import pytest
import torch

from mbrl.grad.arm_env import RSP, GradArm
from mbrl.grad.env import NA
from mbrl.grad.warm import same_function, widen
from mbrl.mpc.nets import MLP, checkpoint
from rl.arm import contract as AC


@pytest.fixture(scope="module")
def stand_ckpt():
    torch.manual_seed(0)
    net = MLP(72, NA, last_scale=0.5)
    with torch.no_grad():   # a normaliser that has seen something: means and spreads not 0 / 1
        net.obs_normalizer._mean.normal_(0.0, 0.1)
        net.obs_normalizer._var.uniform_(0.01, 1.0)
        net.obs_normalizer._std.copy_(net.obs_normalizer._var.sqrt())
        net.obs_normalizer.count.fill_(1000)
    return net, checkpoint(net, MLP(72 + 6, 1), 80)


def test_widen_gives_the_old_actions_for_either_request(stand_ckpt):
    net, ck = stand_ckpt
    wide = widen(ck, 1)
    assert wide.mlp[0].in_features == AC.OBS_DIM and int(wide.obs_normalizer.count) == 1000
    obs = torch.randn(256, AC.OBS_DIM)
    for r in (0.0, 1.0, 7.0):
        obs[:, AC.REQUEST_COLUMN] = r
        assert same_function(net, wide, obs) == 0.0


def test_widened_spreads_change_nothing_at_the_mean_and_something_away_from_it(stand_ckpt):
    net, ck = stand_ckpt
    wide = widen(ck, 1, {8: 0.72, 52: 1.0})
    assert float(wide.obs_normalizer._std[0, 8]) == pytest.approx(0.72)
    assert float(wide.obs_normalizer._var[0, 52]) == pytest.approx(1.0)
    at_mean = torch.cat((net.obs_normalizer._mean.expand(8, -1), torch.ones(8, 1)), 1)
    assert same_function(net, wide, at_mean) == 0.0
    away = at_mean.clone()
    away[:, 8] -= 1.5                                      # the right shoulder raised
    assert same_function(net, wide, away) > 1e-3
    with pytest.raises(ValueError):
        widen(ck, 1, {72: 1.0})                            # only old columns can be widened


def test_arm_env_observes_the_request_and_books_the_shoulder():
    env = GradArm(2, seed=2, schedule="score")
    obs = env.observe()
    assert obs.shape == (2, AC.OBS_DIM) and obs[:, AC.REQUEST_COLUMN].tolist() == [0.0, 0.0]
    a = torch.zeros(2, NA, dtype=env.dtype)
    a[:, AC.RSP_ACTION] = -1.0
    with torch.no_grad():
        env.between_steps()
        r, info = env.step(a)
    assert torch.isfinite(r).all()
    assert (info["shoulder_copper_J"] > 0).all() and (info["shoulder_supplied_J"] != 0).all()
    assert env.plant.ledger.copper_j is not None


def test_arm_state_is_put_back_exactly_with_its_memory():
    """The learner replays every control step from the state it kept: request and reference included."""
    env = GradArm(2, seed=5, schedule="train")
    a = torch.zeros(2, NA, dtype=env.dtype)
    with torch.no_grad():
        for _ in range(3):
            env.between_steps()
            env.step(a)
        env.between_steps()
        kept = env.get_state()
        assert "mem:ref" in kept and "mem:request" in kept
        r1, i1 = env.step(a + 0.1)
        q1 = env.plant.q.clone()
        for _ in range(2):          # move on, so the memory changes
            env.between_steps()
            env.step(a)
        env.set_state(kept)
        r2, i2 = env.step(a + 0.1)
    assert torch.equal(r1, r2) and torch.equal(q1, env.plant.q) and torch.equal(i1["ref"], i2["ref"])


def test_arm_window_step_by_step_equals_one_graph():
    """GradArm under the learner: the co-state window gives the one-graph action gradients (request on and off)."""
    from mbrl.grad.train import window, window_one_graph

    args = SimpleNamespace(steps=3, clip=3.0, action_noise=0.05, gamma=0.99, terminal_seconds=1.0,
                           terminal_kinetic=1.0, fall_weight=1.0)
    torch.manual_seed(1)
    policy = MLP(AC.OBS_DIM, NA, last_scale=0.5).double()
    out = []
    for fn in (lambda e: window(e, policy, args)["g"], lambda e: window_one_graph(e, policy, args)):
        # seeded BEFORE the env: the firmware draws the first delays from torch's global generator
        # (ph_k1.firmware.draw_lags without a generator), so `seed=4` alone does not make two envs equal
        torch.manual_seed(7)
        env = GradArm(2, seed=4, schedule="train", delay_ms=(10.0, 70.0))
        env.mem = {**env.mem, "request": torch.tensor([0.0, 1.0], dtype=env.dtype),
                   "ref": torch.tensor([0.0, -0.8], dtype=env.dtype)}
        out.append(fn(env))
    assert out[0].shape == (3, 2, NA)
    assert torch.allclose(out[0], out[1], rtol=1e-8, atol=1e-12), float((out[0] - out[1]).abs().max())
    assert float(out[0][:, 1, AC.RSP_ACTION].abs().sum()) > 0.0
    assert RSP == 6


REPO = __import__("pathlib").Path(__file__).resolve().parents[1]
START = REPO / "policies" / "grad-stand-v1c_80.pt"
SPREADS = REPO / "steps" / "A1_spreads.json"


def test_both_plants_pay_the_same_for_the_same_raise():
    """Rule B raises the arm on the C++ plant (rl/arm/env.py); the Python plant gets the same actions.  Every smooth
    term of every step must agree within 1e-5 (as W2 for walking).  Measured 3 Dec 2026 over 1.2 s: worst term 5.4e-7
    (joint_vel), the shoulder angle equal to 1e-16.  The joint speeds the two plants report differ by up to 2.5e-3
    rad/s while the arm swings (1.2e-4 in the scaled input), hence the looser bar on the inputs."""
    import json
    from dataclasses import replace

    from rl.arm.baselines import RulePolicy
    from rl.arm.env import ArmConfig, ArmEnv, quiet
    from rl.arm.evaluate import load_arm_policy
    from rl.arm.task import SMOOTH, ArmParams

    params = replace(ArmParams(), score_first_s=0.1)          # the request comes on at 0.1 s
    cpp = ArmEnv(quiet(ArmConfig(num_envs=1, device="cpu", dtype="float64", seed=3, joint_noise=0.0),
                       schedule="score", params=params))
    py = GradArm(1, seed=3, schedule="score", params=params, joint_noise=0.0)
    net, _ = load_arm_policy(str(START), json.loads(SPREADS.read_text()), dtype=torch.float64)
    rule_b = RulePolicy(net, "B", cpp.task, lambda: cpp.mem["ref"], n_in=AC.OBS_DIM)
    obs = cpp.get_observations()
    worst, total = {}, [0.0, 0.0]
    with torch.no_grad():
        assert torch.equal(obs["policy"], py.observe())
        for _ in range(60):
            py.between_steps()          # the C++ env moves its request on at the end of a step, the Python one here
            assert float(cpp.mem["request"][0]) == float(py.mem["request"][0])
            assert float((obs["policy"] - py.observe()).abs().max()) < 1e-3
            a = rule_b(obs["policy"]).double()
            obs, reward, _, extras = cpp.step(a)
            _, log = py.step(a)
            for k in SMOOTH:
                d = float((cpp.cfg.rewards[k] * 0.02 * extras["terms"][k] - log["terms"][k]).abs().max())
                worst[k] = max(worst.get(k, 0.0), d)
            total[0] += float(reward)
            total[1] += float(log["reward_all"])
    assert float(py.plant.q[0, 7 + RSP]) < -1.4                        # the arm went up: the test saw a raise
    assert float((cpp.plant.q - py.plant.q).abs().max()) < 1e-9
    assert max(worst.values()) < 1e-5, {k: v for k, v in worst.items() if v > 1e-6}
    assert total[0] == pytest.approx(total[1], abs=1e-5)


def test_request_groups_add_up_to_the_whole_batch():
    """train.window's A1 logs: the cut share of the robots asked to raise and of the others, weighted by their
    share of robot-steps, is the batch's cut share (no fall in the window, so every step counts)."""
    from mbrl.grad.train import window

    args = SimpleNamespace(steps=4, clip=1.0, action_noise=0.05, gamma=0.99, terminal_seconds=1.0,
                           terminal_kinetic=1.0, fall_weight=1.0)
    torch.manual_seed(3)
    policy = MLP(AC.OBS_DIM, NA, last_scale=0.5).double()
    torch.manual_seed(7)
    env = GradArm(6, seed=4, schedule="train")
    env.mem = {**env.mem, "request": torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0], dtype=env.dtype)}
    out = window(env, policy, args)
    arm, stats = out["arm"], out["stats"]
    assert not bool(out["fell"].any())
    share = arm["request_share"]
    assert 0.0 < share < 1.0
    both = share * arm["clipped_on"] + (1 - share) * arm["clipped_off"]
    assert both == pytest.approx(stats["clipped"], rel=1e-6)          # (the batch's share is a float32 mean)
    assert stats["clipped"] > 0.0                                  # clip at the median: about half are cut
    for k in ("median_on", "median_off", "track_error_on_deg", "track_error_off_deg"):
        assert arm[k] >= 0.0 and arm[k] == arm[k], k
