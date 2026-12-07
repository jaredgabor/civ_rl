# Civ-RL

A small Civilization-inspired tactical combat simulator for studying reinforcement learning.

The deterministic siege engine, first 6×6 benchmark, visualization, replay,
RL environment/baselines, and training harness are implemented. Three
independently trained policies now capture across held-out open-map placements
while retaining the original opening; see the
[Step 1 results and handoff](planning_docs/STEP1/STEP1_PLACEMENT_RESULTS_AND_HANDOFF.md).
The proposed next milestone is the streamlined, two-seed
[Step 2 terrain-routing plan](planning_docs/STEP2/STEP2_TERRAIN_IMPLEMENTATION_PLAN.md).
See the [implementation plan](planning_docs/ENGINE/IMPLEMENTATION_PLAN.md), [ordered tickets](planning_docs/ENGINE/IMPLEMENTATION_TICKETS.md), [progress log](planning_docs/IMPLEMENTATION_PROGRESS.md), and [engine readiness audit](planning_docs/ENGINE/ENGINE_READINESS.md).

Planning documents are grouped by phase under `planning_docs/`: [engine](planning_docs/ENGINE/IMPLEMENTATION_PLAN.md), [RL foundation](planning_docs/RL/RL_IMPLEMENTATION_PLAN.md), [reward experiments](planning_docs/REWARD/RL_REWARD_EXPERIMENT_PLAN.md), [Step 1](planning_docs/STEP1/STEP1_PLACEMENT_IMPLEMENTATION_PLAN.md), [Step 2](planning_docs/STEP2/STEP2_TERRAIN_IMPLEMENTATION_PLAN.md), and [model migration](planning_docs/MODEL_MIGRATION/MODEL_MIGRATION_IMPLEMENTATION_PLAN.md). The [roadmap](planning_docs/ROADMAP/NEXT_STEPS_ROADMAP.md) and [speedup plan](planning_docs/SPEEDUP/SPEEDUP_TRAINING_IMPLEMENTATION_PLAN.md) have their own folders; the [progress log](planning_docs/IMPLEMENTATION_PROGRESS.md) stays directly in `planning_docs/`, while the [working instructions](AGENTS.md) stay at the repository root.

Set up the locked environment with `uv sync --locked`. Run tests with `uv run --locked pytest`, lint with `uv run --locked ruff check .`, and check formatting with `uv run --locked ruff format --check .`.

The optional RL tools use `uv sync --locked --group rl`. For RL work, include
`--group rl` in test and Ruff commands, e.g. `uv run --locked --group rl pytest`.
The lockfile currently resolves Gymnasium 1.4.0, SB3/SB3-Contrib 2.9.0,
PyTorch 2.14.1, and TensorBoard 2.21.0 on the existing Python 3.13 environment.
For defended-city training, the normal two-seed launch command and optional
CPU/MPS selection are documented in the
[S04–S05 training guide](planning_docs/SPEEDUP/S04_S05_IMPLEMENTATION_REPORT.md).
The approved [RL plan](planning_docs/RL/RL_IMPLEMENTATION_PLAN.md) defines this phase.
The [R06 pilot report](planning_docs/RL/R06_PILOT_REPORT.md) records the original 249,856-action
run. The [reward experiment plan](planning_docs/REWARD/RL_REWARD_EXPERIMENT_PLAN.md) specifies the
new reward and the comparison against that pilot. The reward and comparison
tools and the subsequent varied-placement experiment are complete.

Run the reference win through Gymnasium with
`uv run --locked --group rl python -m rl.evaluate --baseline scripted`.
Evaluate 50 validation episodes with `--baseline random` or `--baseline untrained`;
the latter initializes a network without training it. Use
`--baseline untrained --mode deterministic` for its single greedy rollout.
Add `--output outputs/rl/my-baseline --render` to save reports, verified engine
replays, reward sidecars, text logs, and opening/final PNGs. Choose a new output
directory for each run. The [R04 baseline report](planning_docs/RL/RL_BASELINE_REPORT.md) records
the measured starting point; the 200-seed `--bank final` remains for the later
confirmation experiment.

`rl.env.CivSiegeEnv` exposes a 36-value observation and 115 fixed action slots.
The final observation value is accepted engine actions divided by 140. The
default `turn-damage-v2` reward favors earlier capture, gives small credit for
damage at the turn limit, and removes the discount incentive to delay failure.
Use `--reward-preset legacy` to train a matched old-reward control with the
same 36-value observation. Checkpoints from the original 35-value pilot are
not loadable under the new contract; its saved reports remain comparable.
Get the mask with `env.action_masks()` after reset and each step; choose an
action for any eligible unit, then call `env.step(action_id)`. All three engine
outcomes, including the intrinsic turn-20 deadline, set `terminated=True`.
The policy must receive the current mask on every prediction. Invalid masked
requests receive the documented unchanged-state penalty for generic checkers;
the evaluator treats any such request as an error. The engine's rules are
unchanged, and this observation contract accepts only the canonical scenario.

Run a bounded masked PPO smoke experiment with
`uv run --locked --group rl python -m rl.train --seed 0 --steps 1024 --output outputs/rl/my-smoke`.
Each run needs a new output directory. The runner records an experiment
manifest, per-episode CSV, TensorBoard/CSV diagnostics, initial/latest/selected
checkpoints, and separate deterministic and stochastic validation reports.
`--eval-every 25000` counts aggregate training actions; `--max-seconds` adds a
wall-clock budget. PPO finishes a complete rollout when the action budget is
reached, so actual actions can exceed `--steps` by less than one rollout. The
reported training throughput excludes validation time. This smoke command
tests the harness; it is too short to establish learning.

Reload a checkpoint in a fresh process with
`uv run --locked --group rl python -m rl.evaluate --model outputs/rl/my-smoke/checkpoints/selected.zip --mode deterministic --bank validation`.
The evaluator reads the run manifest to recover the observation, action, and
reward configuration. The 200-seed final bank is reserved for the later
confirmation experiment. Checkpoints support further work, but the runner does
not claim bit-for-bit continuation of an interrupted PPO rollout.

For a staged experiment, pass `--experiment-root outputs/rl/r06-seed0` and put
each `--output` in a fresh directory beneath it. The shared
`experiment.json` ledger reserves full rollouts before each run, records actual
actions and wall time afterward, and enforces the approved 3,000,000-action /
7,200-second limits across runs. A run stops at the next safe training step
after its remaining wall time expires, so a small overrun is possible. A
completed run can be continued with
`--resume-from outputs/rl/r06-seed0/<prior-run>/checkpoints/latest.zip`;
`--steps` then means additional actions. The new run retains the previous
selected checkpoint as a candidate, validates matching configuration and
validation seeds, and records its parent checkpoint. The weights and optimizer
continue, while environment and sampling streams restart. The ledger blocks
new runs if a process dies before its reservation is finalized, so that
interrupted work must be reconciled before spending more of the budget.
Standalone evaluation can pass `--experiment-root` with an output directory
inside that root to charge its wall time to the shared ledger. To compare saved
validation outcomes without loading incompatible old checkpoints, run
`uv run --locked --group rl python -m rl.compare --run historic:0:outputs/rl/r06-seed0-20261013/smoke-10000 --run historic:0:outputs/rl/r06-seed0-20261013/pilot-continue-to-250k --run new:0:outputs/rl/<new-run> --output outputs/rl/<comparison>`.
The comparison writes `comparison.json`, `comparison.md`, and `curves.png`;
only checkpoints with the same actual training-action count are directly matched.

Run the verified victory script with `uv run --locked python -m debug.cli --trace initial-victory`. It prints the opening state and every action, event, and resulting state. `--trace melee-only-defeat` and `--trace initial-timeout` select the other named scripts. For a custom action list, use `--actions path/to/actions.json --scenario initial-siege`; the JSON file is an array of objects such as `{"kind":"move","unit_id":0,"destination":[3,2]}`.

For a headless visual frame, `DebugRenderer` in `render.debug_renderer` accepts a `Game.snapshot()` plus optional last action/events. `render_rgb_array(snapshot)` returns a `uint8` RGB array shaped `(height, width, 3)` (default 700×1100×3). `save_png(snapshot, path)` writes only to an explicit caller-supplied `.png` path; no render method opens a window or saves by default.

The HUD's unit detail is display-only. Each action explicitly names its unit, and `Game.legal_actions()` is recomputed across all eligible units after every action. There is no required unit order: an agent can move unit 0 one hex, move unit 2, then spend unit 0's remaining movement point before `EndTurn`. The renderer's `selected_unit_id` only chooses which unit to inspect or highlight; it does not select or lock a unit for gameplay.

To create and inspect a self-contained replay, run `mkdir -p outputs`, then `uv run --locked python -m replay.cli --trace initial-victory --save-record outputs/victory.json --frame 0:outputs/opening.png --frame 12:outputs/victory.png`. Recheck it in a fresh process with `uv run --locked python -m replay.cli --input outputs/victory.json`. Frame index 0 is the opening state; index *N* follows action *N−1*. Output files are ignored by Git. For a repeatable render-free speed check, use `uv run --locked python -m replay.benchmark --episodes 500`.
