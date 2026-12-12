# bench: training KPIs

`training_kpis.py` compares two or more PPO trainings using only what the GPU runs logged. No policy is run.

## What it reads

For each run folder, as fetched from Kaggle (for example `Training Polices/pH/0_walk-ph-v2`):

- `runs/<run>/events.out.tfevents.*`: the TensorBoard event files. Every file and every point is read, without
  thinning.
- `logs/train.log`: rsl-rl's printout. The script uses its "Total steps" lines (the number of updates and the steps
  per update) and the pH plant's "batched solve failed on the GPU" message.

The pH walk (`Full Body/rl/common/harness.py`) and the team's MuJoCo kit (`kaggle/train_mujoco.py`) write some
signals under different tag names. The script maps both spellings to one column (`SIGNALS` in the script).

## Command

```bash
cd "<Model Based RL>"
~/Dokumente/Robotics/venv/bin/python bench/training_kpis.py \
    "<Training Polices>/pH/0_walk-ph-v2" \
    "<Training Polices>/PPO Normal/0_walk-mujoco-v1" \
    --out "<Training Polices>/Diagramms/2026-12-12_0_walk-mujoco-v1_vs_0_walk-ph-v2"
```

Colours follow the order of the run folders: the first is blue, the second orange.

## Output layout

One folder per analysis: `Training Polices/Diagramms/<date>_<run A>_vs_<run B>/`.

- `data/signals.csv`: one row per run and update, with the total steps, PPO-loop hours, clock hours and every signal.
- `data/fall_windows.csv`: one fall share per closed curriculum window.
- `data/meta.json`: the git commit and whether `bench/` changed since it, the command, the inputs, and the tag used
  for each signal.
- `figures/`:
  - D1: progress against environment steps;
  - D2: progress against PPO-loop hours;
  - D3: PPO signals;
  - D4: compute;
  - each as PDF and PNG, plus `T1.md` with the totals.
- `ANALYSIS.md`: written by hand. It says what was compared and what the figures show.

## When it stops with an error

The script stops instead of drawing something wrong when:

- an input is missing;
- a signal it reads has a NaN or infinite value (a diverged run);
- a signal is logged twice for one update;
- a per-update signal has a hole;
- "Total steps" restarts or goes backwards. Resumed runs are not supported yet.

## Dependencies

numpy, matplotlib and tensorboard. tensorboard is not listed in `requirements.txt`, but rsl-rl's logger needs it too,
and the local venv has it.

Tests: `scripts/test_all.sh -k training_kpis`.
