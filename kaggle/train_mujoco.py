"""Kaggle kernel: plain PPO on the team's MuJoCo walk (k1_sprint, physics through rl_core's mjlab adapter).

The model-free reference for the walk on the pH plant: the same task (Eric Plass's walk task, the variant walk_v9
was trained on), the same agent contract, trained by the team's own code in MuJoCo.

Code from git: private snapshots of the team's k1_sprint (akuduku/k1-sprint) and rl_core (akuduku/k1-rl-core),
cloned with GITHUB_TOKEN.  GITHUB_TOKEN and WANDB_API_KEY come from the private dataset <user>/k1-secrets
(kaggle/run.sh attaches it; kaggle/update_github_token.sh replaces the token).  Packages: k1_sprint's
requirements.lock in a uv venv (Python 3.13, torch cu126), as its README sets them up.

k1_sprint/train.py runs unchanged inside WRAPPER (below), which adds W&B: every scalar rsl-rl writes to TensorBoard
goes to W&B at the same iteration; gradient norms of actor and critic before clipping (Grad/*, also in TensorBoard);
weight and gradient histograms every 100 updates; a video of the current policy every VIDEO_EVERY_MIN minutes (Video/walk) and
of the final one (Video/final) (rl_core.eval.record: the sprint's scripted run, in its own process); the final policy, model and
configs as a W&B artifact.

Kept in /kaggle/working: runs/<RUN_NAME>/ (model_<N>.pt every 100 updates, cfgs.pkl, policy.pt, TensorBoard
events), videos/ (mp4 + the policy_<N>.pt each was filmed from), logs/, summary.txt.
run.sh overrides the settings below in the copy it pushes:  TASK=mujoco-walk kaggle/run.sh RUN_NAME=... MINUTES=...
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

TASK = "mujoco-walk"
BRANCH = "main"                          # the Model Based RL branch this kit came from (logged only)
RUN_NAME = "walk-mujoco-v1"
VARIANT = "base"                         # train.py --variant: base = the task walk_v9 was trained on (the pH walk's)
NUM_ENVS = 4096
MINUTES = 600.0                          # training wall-clock budget (train.py --minutes, checked every 100 updates)
MAX_ITERATIONS = 1000000                 # train.py --max_iterations; MINUTES ends the run first
VIDEO_EVERY_MIN = 60.0                   # a video of the current policy this often; 0 = only the final one
TRAIN_ARGS = ""                          # extra train.py arguments, e.g. "--resume /kaggle/input/.../model_900.pt"
SPRINT_BRANCH = "main"
RL_CORE_BRANCH = "main"
WANDB_ENTITY = "karl-jahnel-universit-t-leipzig"
WANDB_PROJECT = "Akos K1 Walk PPO"
SETTINGS = ("TASK", "BRANCH", "RUN_NAME", "VARIANT", "NUM_ENVS", "MINUTES", "MAX_ITERATIONS", "VIDEO_EVERY_MIN",
            "TRAIN_ARGS", "SPRINT_BRANCH", "RL_CORE_BRANCH", "WANDB_ENTITY", "WANDB_PROJECT")

SPRINT_REPO = "https://github.com/akuduku/k1-sprint.git"
RL_CORE_REPO = "https://github.com/akuduku/k1-rl-core.git"
WORK = Path(os.environ.get("K1_WORK", "/kaggle/working"))
SRC = Path("/tmp/src")
SPRINT, RL_CORE = SRC / "k1_sprint", SRC / "rl_core"
VENV = Path("/tmp/venv")
PY = VENV / "bin" / "python"
LOGS, RUNS, VIDEOS = WORK / "logs", WORK / "runs", WORK / "videos"

CHECK = """
import importlib.metadata as md, torch, warp, mujoco
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("mujoco", mujoco.__version__, "| warp", warp.__version__, "| mjlab", md.version("mjlab"),
      "| rsl-rl", md.version("rsl-rl-lib"), "| wandb", md.version("wandb"))
warp.init()
"""

RENDER_PROBE = """
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom size=".1"/></worldbody></mujoco>')
r = mujoco.Renderer(m, height=480, width=640)
r.update_scene(mujoco.MjData(m))
print("render ok", r.render().shape)
"""

WRAPPER = r'''"""k1_sprint/train.py, unchanged, with W&B (written by the Kaggle kernel train_mujoco.py):
    python k1_wandb_train.py --sprint-dir DIR --project P --name N --videos DIR [...] -- <train.py arguments>"""
import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

split = sys.argv.index("--")
ap = argparse.ArgumentParser()
ap.add_argument("--sprint-dir", type=Path, required=True)
ap.add_argument("--project", required=True)
ap.add_argument("--entity", default="")
ap.add_argument("--name", required=True)
ap.add_argument("--videos", type=Path, required=True)
ap.add_argument("--video-every-min", type=float, default=60.0)
ap.add_argument("--video-gl", default="", help="MuJoCo GL backend of the video process; empty: no videos")
ap.add_argument("--video-seconds", type=float, default=13.0)
ap.add_argument("--video-timeout-min", type=float, default=20.0, help="a video process running longer is stopped")
ap.add_argument("--hist-every", type=int, default=100, help="weight and gradient histograms every N updates")
ap.add_argument("--config", default="{}", help="JSON: the kernel's settings, for the W&B config")
args = ap.parse_args(sys.argv[1:split])
train_argv = sys.argv[split + 1:]

sys.path.insert(0, str(args.sprint_dir))
os.chdir(args.sprint_dir)
import torch
import torch.utils.tensorboard as tensorboard
import wandb

wandb.init(project=args.project, entity=args.entity or None, name=args.name, dir=os.environ.get("WANDB_DIR", "/tmp"),
           config={"kernel": json.loads(args.config), "train_argv": train_argv})
STEP = [0]          # the iteration of the newest W&B row; W&B steps must not go back


class MirrorWriter(tensorboard.SummaryWriter):
    """rsl-rl's TensorBoard writer (it imports SummaryWriter when a learn() starts); each scalar also goes to W&B."""

    def add_scalar(self, tag, value, global_step=None, *rest, **kw):
        super().add_scalar(tag, value, global_step, *rest, **kw)
        if tag.endswith("/time"):   # rsl-rl's curves over training seconds: their step is not an iteration
            return                  # (W&B plots any key over _runtime)
        if global_step is not None:
            STEP[0] = max(STEP[0], int(global_step))
        wandb.log({tag: float(value)}, step=STEP[0])


tensorboard.SummaryWriter = MirrorWriter

NORMS = {"actor": [], "critic": []}
ACTOR_PARAMS = set()
_clip = torch.nn.utils.clip_grad_norm_


def clip_and_record(parameters, max_norm, *rest, **kw):
    """PPO.update clips actor and critic gradients separately; keep the norms before clipping."""
    parameters = list(parameters)
    norm = _clip(parameters, max_norm, *rest, **kw)
    NORMS["actor" if parameters and id(parameters[0]) in ACTOR_PARAMS else "critic"].append(float(norm))
    return norm


torch.nn.utils.clip_grad_norm_ = clip_and_record

import train  # noqa: E402  k1_sprint/train.py

RUNNER = []


def plain(obj):
    return json.loads(json.dumps(obj, default=str))


class WandbRunner(train.OnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        super().__init__(env, train_cfg, log_dir, device=device)
        RUNNER.append(self)
        ACTOR_PARAMS.update(id(p) for p in self.alg.actor.parameters())
        self.max_grad_norm = train_cfg["algorithm"].get("max_grad_norm") or float("inf")
        self.run_dir = Path(log_dir)
        self.cfgs_logged = False
        self.video_job = None
        self.video_due = time.monotonic() + 60 * args.video_every_min if args.video_every_min > 0 else float("inf")
        wandb.config.update({"train_cfg": plain(train_cfg)}, allow_val_change=True)
        log = self.logger.log

        def log_and_extras(**kw):
            log(**kw)
            self.extras(kw["it"])

        self.logger.log = log_and_extras

    def extras(self, it):
        STEP[0] = max(STEP[0], it)
        writer = self.logger.writer
        for name, norms in NORMS.items():
            if norms and writer is not None:
                writer.add_scalar(f"Grad/{name}_norm_mean", sum(norms) / len(norms), it)
                writer.add_scalar(f"Grad/{name}_norm_max", max(norms), it)
                writer.add_scalar(f"Grad/{name}_clipped_share", sum(n > self.max_grad_norm for n in norms) / len(norms), it)
            norms.clear()
        data = {}
        if it % args.hist_every == 0:
            for name, model in (("actor", self.alg.actor), ("critic", self.alg.critic)):
                for pname, p in model.named_parameters():
                    data[f"Weights/{name}/{pname}"] = wandb.Histogram(p.detach().float().cpu().numpy())
                    if p.grad is not None:   # the last minibatch's, after clipping
                        data[f"Gradients/{name}/{pname}"] = wandb.Histogram(p.grad.detach().float().cpu().numpy())
        if not self.cfgs_logged and (self.run_dir / "cfgs.pkl").exists():
            env_cfg, obs_cfg, reward_cfg, command_cfg, _ = pickle.loads((self.run_dir / "cfgs.pkl").read_bytes())
            wandb.config.update(plain({"env_cfg": env_cfg, "obs_cfg": obs_cfg, "reward_cfg": reward_cfg,
                                       "command_cfg": command_cfg}), allow_val_change=True)
            self.cfgs_logged = True
        data.update(self.poll_video())
        if args.video_gl and self.video_job is None and time.monotonic() >= self.video_due:
            self.video_due = time.monotonic() + 60 * args.video_every_min
            self.start_video(it)
        if data:
            wandb.log(data, step=STEP[0])

    def start_video(self, it, policy=None, key="Video/walk"):
        args.videos.mkdir(parents=True, exist_ok=True)
        if policy is None:
            self.export_policy_to_jit(str(args.videos), f"policy_{it}.pt")   # a deep copy, on the CPU
            policy = args.videos / f"policy_{it}.pt"
        stem = f"{args.name}_{'final_' if key == 'Video/final' else ''}it{it}"
        mp4, log = args.videos / f"{stem}.mp4", args.videos / f"{stem}.log"
        mp4.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "rl_core.eval.record", "--task", "sprint", "--policy", str(policy),
               "--output", str(mp4), "--seconds", str(args.video_seconds)]
        env = {**os.environ, "MUJOCO_GL": args.video_gl, "PYOPENGL_PLATFORM": args.video_gl}
        with open(log, "w") as out:
            proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)
        self.video_job = {"proc": proc, "mp4": mp4, "it": it, "log": log, "key": key, "start": time.monotonic()}
        print(f"[wandb] filming iteration {it} -> {mp4.name}", flush=True)

    def poll_video(self, wait=False):
        job = self.video_job
        if job is None:
            return {}
        left = job["start"] + 60 * args.video_timeout_min - time.monotonic()
        if job["proc"].poll() is None and not wait and left > 0:
            return {}
        try:
            job["proc"].wait(timeout=max(left, 0))
        except subprocess.TimeoutExpired:
            job["proc"].kill()
            job["proc"].wait()
            print(f"[wandb] video of iteration {job['it']} stopped after {args.video_timeout_min:.0f} min", flush=True)
        self.video_job = None
        minutes = (time.monotonic() - job["start"]) / 60
        if job["proc"].returncode == 0 and job["mp4"].exists():
            print(f"[wandb] video of iteration {job['it']} done in {minutes:.1f} min", flush=True)
            return {job["key"]: wandb.Video(str(job["mp4"]), format="mp4", caption=f"iteration {job['it']}"),
                    f"{job['key']}_iteration": job["it"], f"{job['key']}_minutes": minutes}
        print(f"[wandb] video of iteration {job['it']} failed (exit {job['proc'].returncode}): {job['log']}", flush=True)
        return {}


train.OnPolicyRunner = WandbRunner
sys.argv = [str(args.sprint_dir / "train.py"), *train_argv]
try:
    train.main()
except BaseException:
    wandb.finish(exit_code=1)
    raise

runner = RUNNER[0]
final = runner.poll_video(wait=True)
policy = runner.run_dir / "policy.pt"
if args.video_gl and policy.exists():
    runner.start_video(runner.current_learning_iteration, policy, key="Video/final")
    final.update(runner.poll_video(wait=True))
models = sorted(runner.run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
final["Train/final_iteration"] = runner.current_learning_iteration
wandb.log(final, step=STEP[0])
artifact = wandb.Artifact(f"{args.name}-policy", type="model",
                          metadata={"iteration": runner.current_learning_iteration})
for path in [policy, runner.run_dir / "cfgs.pkl", *models[-1:]]:
    if path.exists():
        artifact.add_file(str(path))
wandb.log_artifact(artifact)
wandb.finish()
print(f"[wandb] done: {runner.current_learning_iteration} iterations, {len(models)} checkpoints", flush=True)
'''


def log(msg):
    print(f"[kaggle] {msg}", flush=True)


def run(cmd, logfile, env=None, cwd=None, check=True):
    log("$ " + " ".join(map(str, cmd)))
    with open(LOGS / logfile, "a") as out:
        proc = subprocess.Popen(list(map(str, cmd)), env={**os.environ, **(env or {})}, cwd=cwd,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            sys.stdout.write(line)
            out.write(line)
        code = proc.wait()
    if check and code:
        raise SystemExit(f"{cmd[0]} failed with exit code {code} (logs/{logfile})")
    return code


def secret(name):
    if os.environ.get(name):
        return os.environ[name]
    for path in sorted(Path("/kaggle/input").glob("**/k1_secrets.json")):
        try:
            value = json.loads(path.read_text()).get(name)
        except (OSError, ValueError):
            continue
        if value:
            return value
    return None


def reachable(host):
    try:
        socket.create_connection((host, 443), timeout=5).close()
        return True
    except OSError:
        return False


def clone(repo, branch, dest, token):
    if dest.exists():
        shutil.rmtree(dest)
    helper = '!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f'
    code = run(["git", "-c", "credential.helper=", "-c", f"credential.helper={helper}", "clone", "-q", "--depth", "1",
                "--branch", branch, repo, dest], "install.log", env={"GITHUB_TOKEN": token, "GIT_TERMINAL_PROMPT": "0"},
               check=False)
    if code:
        raise SystemExit(f"git clone of {repo} failed: GITHUB_TOKEN (dataset k1-secrets) needs Contents read access "
                         "to akuduku/k1-sprint and akuduku/k1-rl-core; replace it with kaggle/update_github_token.sh")
    return subprocess.run(["git", "-C", dest, "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip()


def render_backend():
    """EGL, else OSMesa (software), else no videos; probed in a fresh process (the training never touches GL)."""
    for gl in ("egl", "osmesa"):
        if gl == "osmesa":
            run(["bash", "-c", "apt-get install -y -qq libosmesa6 > /dev/null 2>&1 || true"], "install.log", check=False)
        code = run([PY, "-c", RENDER_PROBE], "render.log", env={"MUJOCO_GL": gl, "PYOPENGL_PLATFORM": gl}, check=False)
        log(f"render probe {gl}: {'ok' if code == 0 else f'failed (exit {code})'}")
        if code == 0:
            return gl
    return ""


def main():
    for d in (LOGS, RUNS, VIDEOS):
        d.mkdir(parents=True, exist_ok=True)
    start = time.time()
    settings = {k: globals()[k] for k in SETTINGS}
    log(json.dumps(settings))
    log(f"network: github {'ok' if reachable('github.com') else 'NO'}, pypi {'ok' if reachable('pypi.org') else 'NO'}")
    github, wandb_key = secret("GITHUB_TOKEN"), secret("WANDB_API_KEY")
    missing = [n for n, v in (("GITHUB_TOKEN", github), ("WANDB_API_KEY", wandb_key)) if not v]
    if missing:
        raise SystemExit("secrets missing: " + ", ".join(missing) + " (private dataset <user>/k1-secrets, attached by "
                         "kaggle/run.sh)")
    if run(["nvidia-smi"], "install.log", check=False):
        raise SystemExit("no GPU in this session (Accelerator GPU T4, Internet on)")

    commits = {"k1_sprint": clone(SPRINT_REPO, SPRINT_BRANCH, SPRINT, github),
               "rl_core": clone(RL_CORE_REPO, RL_CORE_BRANCH, RL_CORE, github)}
    log(f"code: {json.dumps(commits)}")

    run([sys.executable, "-m", "pip", "install", "-q", "uv"], "install.log")
    uv = [sys.executable, "-m", "uv"]
    run(uv + ["venv", "-q", VENV, "--python", "3.13"], "install.log")
    run(uv + ["pip", "install", "-q", "--python", PY, "--torch-backend=cu126", "-r", SPRINT / "requirements.lock"],
        "install.log")
    run(uv + ["pip", "install", "-q", "--python", PY, "--no-deps", "-e", RL_CORE], "install.log")
    run([PY, "-c", CHECK], "install.log")
    run(["bash", "-c", "apt-get install -y -qq libegl1 libgl1 libglvnd0 > /dev/null 2>&1 || true"], "install.log",
        check=False)
    gl = render_backend()
    setup_min = (time.time() - start) / 60
    log(f"setup {setup_min:.1f} min; videos: {gl or 'off (no GL backend)'}")

    wrapper = Path("/tmp/k1_wandb_train.py")
    wrapper.write_text(WRAPPER)
    config = {**settings, "commits": commits, "setup_min": round(setup_min, 1)}
    cmd = [PY, wrapper, "--sprint-dir", SPRINT, "--project", WANDB_PROJECT, "--entity", WANDB_ENTITY,
           "--name", RUN_NAME, "--videos", VIDEOS, "--video-every-min", VIDEO_EVERY_MIN, "--video-gl", gl,
           "--config", json.dumps(config), "--",
           "-e", RUN_NAME, "-B", NUM_ENVS, "--max_iterations", MAX_ITERATIONS, "--minutes", MINUTES,
           "--log_root", RUNS, "--variant", VARIANT, *TRAIN_ARGS.split()]
    env = {"WANDB_API_KEY": wandb_key, "WANDB_DIR": "/tmp", "MUJOCO_GL": "disable", "PYOPENGL_PLATFORM": "egl",
           "OMP_NUM_THREADS": "1"}
    t0 = time.time()
    code = run(cmd, "train.log", env=env, cwd=SPRINT, check=False)
    train_min = (time.time() - t0) / 60

    run_dir = RUNS / RUN_NAME
    models = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    summary = [f"run {RUN_NAME}: exit {code}, setup {setup_min:.1f} min, training + videos {train_min:.1f} min",
               f"code {json.dumps(commits)}",
               f"checkpoints {len(models)}, last {models[-1].name if models else '-'}, "
               f"policy.pt {'yes' if (run_dir / 'policy.pt').exists() else 'NO'}",
               f"videos {sorted(p.name for p in VIDEOS.glob('*.mp4'))}",
               f"W&B {WANDB_ENTITY}/{WANDB_PROJECT}, run {RUN_NAME}"]
    (WORK / "summary.txt").write_text("\n".join(summary) + "\n")
    for line in summary:
        log(line)
    if code:
        raise SystemExit(f"training failed with exit code {code} (logs/train.log)")


if __name__ == "__main__":
    main()
