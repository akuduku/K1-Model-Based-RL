r"""Warm start: a trained policy gets new inputs without changing what it does (A1: the stand policy + the request).

    net = widen("policies/grad-stand-v1c_80.pt", n_new=1, spreads={8: 0.72365, ...})

The new inputs are appended after the old ones.  Their first-layer weights are 0 and their normaliser entries have
mean 0 and spread 1, so the widened network gives exactly the old network's actions whatever the new inputs say.
`spreads` (D3) replaces the normaliser spread of old columns: the stand policy saw the right arm only at rest (spread
0.014 rad for the shoulder angle), so a raised arm would be an input about 65 spreads away and the robot falls
(stage S0: 8 of 8).  With the spread of a raise the same arm is about 2 spreads away.  This changes the network's
answer away from the column's mean, never at it.  The normaliser's sample count is kept (frozen in A1 anyway).
"""

from __future__ import annotations

from pathlib import Path

import torch

from mbrl.mpc.nets import MLP


def _hidden(sd: dict) -> tuple:
    """The hidden sizes, from the checkpoint's linear layers (mlp.0, mlp.2, ...; the last one is the output)."""
    ws = sorted((int(k.split(".")[1]), v) for k, v in sd.items() if k.startswith("mlp.") and k.endswith(".weight"))
    return tuple(int(w.shape[0]) for _, w in ws[:-1])


def widen(checkpoint: str | Path | dict, n_new: int = 1, spreads: dict | None = None) -> MLP:
    """The checkpoint's actor with `n_new` inputs appended (zero weights, mean 0, spread 1); `spreads` {column:
    spread} overwrites old columns' normaliser spreads.  -> MLP on the CPU, float32 (the checkpoint's dtype)."""
    ck = checkpoint if isinstance(checkpoint, dict) else torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck.get("actor_state_dict", ck)
    w0 = sd["mlp.0.weight"]
    n_old = int(w0.shape[1])
    hidden = _hidden(sd)
    n_out = int(sd[f"mlp.{2 * len(hidden)}.weight"].shape[0])
    net = MLP(n_old + n_new, n_out, hidden=hidden)
    new = {}
    for k, v in sd.items():
        if k == "mlp.0.weight":
            v = torch.cat((v, torch.zeros(v.shape[0], n_new, dtype=v.dtype)), 1)
        elif k == "obs_normalizer._mean":
            v = torch.cat((v, torch.zeros(1, n_new, dtype=v.dtype)), 1)
        elif k in ("obs_normalizer._var", "obs_normalizer._std"):
            v = torch.cat((v, torch.ones(1, n_new, dtype=v.dtype)), 1)
        new[k] = v.clone()
    for c, s in (spreads or {}).items():
        c, s = int(c), float(s)
        if not 0 <= c < n_old:
            raise ValueError(f"spread for column {c}: the old network has columns 0..{n_old - 1}")
        new["obs_normalizer._std"][0, c] = s
        new["obs_normalizer._var"][0, c] = s * s
    net.load_state_dict(new)
    return net.eval()


@torch.no_grad()
def same_function(a: MLP, b: MLP, observations: torch.Tensor) -> float:
    """The largest difference of the two networks' actions; each sees the first columns it has inputs for."""
    na, nb = a.mlp[0].in_features, b.mlp[0].in_features
    x = observations.to(a.mlp[0].weight.dtype)
    return float((a(x[:, :na]) - b(x[:, :nb].to(b.mlp[0].weight.dtype))).abs().max())
