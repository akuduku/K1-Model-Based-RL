r"""A1 on the differentiable pH plant: Full Body's rl/arm task (rl/arm/task.py) on the stand set-up, with autograd
from the cost back to the actions.

    observation (rl/arm/contract.py: the stand's 72 + the request) -> policy -> decode -> firmware chain
    (clamp, slew, delay, motor driver) -> 20 plant steps of 1 ms -> the A1 cost of rl/arm/task.py

Everything physical is GradStand's (plant, firmware, world, pushes, delays, noise, falls).  What A1 adds:
  * the task's memory (request, its timer, episode time, the reference) in `self.mem`: GradEnv keeps and puts it back
    by name ("mem:<name>"), so the learner's backward pass replays every control step with the reference it had;
    the memory changes only in between_steps(), outside the derivative;
  * the cost against one reference pose x_opt(t) (rl/arm/task.py), term 2 against x_opt at the window's end;
  * the plant's per-joint energy book (Ledger(joints=True)): the right shoulder pitch's own electrical energy, copper
    heat and gearbox loss per step, and the five per-robot flows the learner's energy balance needs.

`schedule`: "train" (random request times, about half on) or "score" (rl/arm/task.py ArmParams: 10 per 60 s).
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from mbrl import paths  # noqa: F401  (puts Full Body on sys.path)
from mbrl.grad.env import POLICY_DT, SUBSTEPS, GradStand
from ph_k1.plant import Ledger
from rl.arm import contract as AC
from rl.arm.task import SMOOTH, STATE_TERMS, ArmParams, ArmTask
from rl.stand.env import REWARDS

NA = AC.NUM_ACTIONS
RSP = AC.RSP


class GradArm(GradStand):
    """rl/arm's task on the differentiable Python plant (the stand set-up, quiet by default)."""

    STATE_COSTS = STATE_TERMS + ("kinetic_J",)

    def __init__(self, robots: int, seed: int = 1, schedule: str = "train", params: ArmParams | None = None, **kw):
        if schedule not in ("train", "score"):
            raise ValueError(f"schedule {schedule!r}: train or score")
        self.schedule, self.task, self.mem = schedule, None, None
        super().__init__(robots, seed=seed, **kw)      # plant, firmware, contract, the first reset
        self.task = ArmTask(self.model, params, dtype=self.dtype, device=self.device)
        self.mem = self.task.new_memory(self.B, self._rand_n, schedule)
        self.plant.ledger = Ledger.zeros(self.B, self.dtype, self.device, joints=True)

    def _rand_n(self, *shape) -> torch.Tensor:
        return self._rand(shape)

    # ------------------------------------------------------------------ state
    def detach(self) -> None:
        super().detach()
        self.plant.ledger = Ledger.zeros(self.B, self.dtype, self.device, joints=True)

    def reset(self, ids: torch.Tensor | None = None) -> None:
        super().reset(ids)
        if self.task is None:                           # GradStand.__init__'s first reset: the task comes after it
            return
        if ids is None:
            self.mem = self.task.new_memory(self.B, self._rand_n, self.schedule)
        else:
            self.mem = self.task.reset_memory(self.mem, ids.reshape(-1), self._rand_n, self.schedule)
        self.plant.ledger = Ledger.zeros(self.B, self.dtype, self.device, joints=True)

    def between_steps(self) -> None:
        """The delays, then the request and the reference: one control step on (outside the derivative)."""
        super().between_steps()
        self.mem = self.task.update_request(self.mem, POLICY_DT, self._rand_n, self.schedule)
        self.mem = self.task.advance_reference(self.mem, POLICY_DT)

    # ------------------------------------------------------------------ observations
    def observe(self, noise: bool = True) -> torch.Tensor:
        base = super().observe(noise)
        return torch.cat((base, self.mem["request"].reshape(-1, 1).to(base.dtype)), -1)

    # ------------------------------------------------------------------ one control step, as a function
    def _advance(self, a, push, lag, q, p, xi, lam, ring, ring_idx, last_target, actions, qd, ref, request):
        """(action, push, state before, reference) -> (reward, watts, terms, contacts, state after, energy).
        Everything it reads comes in through the arguments (torch.utils.checkpoint may run it again)."""
        pl, fw = self.plant, self.fw
        pl.q, pl.p, pl.xi, pl.lam = q, p, xi, lam
        fw.ring, fw.ring_idx, fw.last_target = ring.clone(), ring_idx, last_target
        fw.lag = lag
        pl.ledger = Ledger.zeros(self.B, pl.dtype, pl.device, joints=True)
        info = fw.policy_step(self.contract.decode(a), SUBSTEPS, push_dv=push)
        nu = pl.velocity()
        qd1, v_body, gyro = nu[:, 6:], nu[:, 3:6], info.extra["gyro"]
        led = pl.ledger
        copper_w = led.copper / POLICY_DT
        q1 = pl.q
        g = self.contract.projected_gravity(q1[:, 3:7])
        mem = {**self.mem, "ref": ref, "request": request}
        terms = self.task.terms(q1[:, 7:], qd1, qd, g, q1[:, 2], self.stand_height, v_body, gyro, a, actions,
                                copper_w, mem, POLICY_DT)
        weighted = self.task.weighted(terms, POLICY_DT)
        flows = torch.stack((led.supplied, led.copper, led.gearbox, led.contact, led.stops), -1) / POLICY_DT
        shoulder = torch.stack((led.supplied_j[:, RSP], led.copper_j[:, RSP], led.gearbox_j[:, RSP]), -1)
        return (weighted.sum(0), copper_w, weighted, info.contact_active.to(self.dtype),
                pl.q, pl.p, pl.xi, pl.lam, fw.ring, fw.ring_idx, fw.last_target, qd1, v_body, gyro, flows, shoulder)

    def step(self, a: torch.Tensor, push: torch.Tensor | None = None):
        """-> (reward (B,) of the smooth terms, dict of logged numbers).  Differentiable in a and in the state."""
        pl, fw = self.plant, self.fw
        if push is None:
            push = self._z(3)
        lag = fw.lag.clone()
        state = (pl.q, pl.p, pl.xi, pl.lam, fw.ring, fw.ring_idx, fw.last_target, self.actions, self.qd,
                 self.mem["ref"], self.mem["request"])
        if self.use_checkpoint and torch.is_grad_enabled():
            out = torch_checkpoint(self._advance, a, push, lag, *state, use_reentrant=False)
        else:
            out = self._advance(a, push, lag, *state)
        reward, copper_w, weighted, self.contact = out[:4]
        pl.q, pl.p, pl.xi, pl.lam, fw.ring, fw.ring_idx, fw.last_target = out[4:11]
        self.prev_qd, self.prev_actions = self.qd, self.actions
        self.qd, self.v_body, self.gyro = out[11:14]
        flows, shoulder = out[14].detach(), out[15].detach()
        self.actions = a
        with torch.no_grad():   # the terms without a derivative, as rl/stand/env.py counts them
            both = ((self.contact @ self.left_sole) > 0) & ((self.contact @ self.right_sole) > 0)
            others = ((self.contact @ self.other_body) > 0).sum(-1).to(self.dtype)
            counted = POLICY_DT * (REWARDS["alive"] + REWARDS["feet_grounded"] * both.to(self.dtype)
                                   + REWARDS["undesired_contacts"] * others
                                   + REWARDS["termination"] * self.fallen().to(self.dtype))
        return reward, {"copper_W": copper_w.detach(), "terms": {k: weighted[i].detach() for i, k in enumerate(SMOOTH)},
                        "reward_all": reward.detach() + counted,
                        "supplied_W": flows[:, 0], "gearbox_W": flows[:, 2], "contact_W": flows[:, 3],
                        "stops_W": flows[:, 4],
                        "shoulder_supplied_J": shoulder[:, 0], "shoulder_copper_J": shoulder[:, 1],
                        "shoulder_gearbox_J": shoulder[:, 2],
                        "request": self.mem["request"].detach(), "ref": self.mem["ref"].detach(),
                        "rsp_angle": pl.q[:, 7 + RSP].detach()}

    # ------------------------------------------------------------------ term 2
    def state_costs(self) -> torch.Tensor:
        """(B, len(STATE_COSTS)) >= 0: the pose's costs per second against x_opt, and the kinetic energy [J]."""
        pl = self.plant
        q, nu = pl.q, pl.velocity()
        g = self.contract.projected_gravity(q[:, 3:7])
        pose = self.task.state_terms(q[:, 7:], g, q[:, 2], self.stand_height, self.mem)
        return torch.cat((pose, (0.5 * (pl.p * nu).sum(-1))[:, None]), -1)

    @staticmethod
    def fixed_term2_weights(seconds: float = 1.0, kinetic: float = 1.0) -> tuple:
        return (seconds,) * len(STATE_TERMS) + (kinetic,)

    def terminal_cost(self, seconds: float = 1.0, kinetic: float = 1.0) -> torch.Tensor:
        """Term 2: the kinetic energy (per joule) and the pose costs against x_opt at this moment, charged as if they
        stayed for `seconds` more (the stand's term 2 with x_opt in place of home, plus arm_track).  -> (B,) >= 0."""
        w = torch.as_tensor(self.fixed_term2_weights(seconds, kinetic), dtype=self.dtype, device=self.device)
        return (self.state_costs() * w).sum(-1)
