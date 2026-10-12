# Civ-RL

A small Civilization-inspired tactical combat simulator for studying reinforcement learning.

The deterministic siege engine, first 6×6 benchmark, visualization, replay, and
RL environment/baselines are implemented. Civ-RL policy training comes next.
See the [implementation plan](IMPLEMENTATION_PLAN.md), [ordered tickets](IMPLEMENTATION_TICKETS.md), [progress log](IMPLEMENTATION_PROGRESS.md), and [engine readiness audit](ENGINE_READINESS.md).

Set up the locked environment with `uv sync --locked`. Run tests with `uv run --locked pytest`, lint with `uv run --locked ruff check .`, and check formatting with `uv run --locked ruff format --check .`.

The optional RL tools use `uv sync --locked --group rl`. For RL work, include
`--group rl` in test and Ruff commands, e.g. `uv run --locked --group rl pytest`.
The lockfile currently resolves Gymnasium 1.4.0, SB3/SB3-Contrib 2.9.0,
PyTorch 2.14.1, and TensorBoard 2.21.0 on the existing Python 3.13 environment.
The approved [RL plan](RL_IMPLEMENTATION_PLAN.md) defines this phase.

Run the reference win through Gymnasium with
`uv run --locked --group rl python -m rl.evaluate --baseline scripted`.
Evaluate 50 validation episodes with `--baseline random` or `--baseline untrained`;
the latter initializes a network without training it. Use
`--baseline untrained --mode deterministic` for its single greedy rollout.
Add `--output outputs/rl/my-baseline --render` to save reports, verified engine
replays, reward sidecars, text logs, and opening/final PNGs. Choose a new output
directory for each run. The [R04 baseline report](RL_BASELINE_REPORT.md) records
the measured starting point; the 200-seed `--bank final` remains for the later
confirmation experiment.

`rl.env.CivSiegeEnv` exposes a 35-value observation and 115 fixed action slots.
Get the mask with `env.action_masks()` after reset and each step; choose an
action for any eligible unit, then call `env.step(action_id)`. All three engine
outcomes, including the intrinsic turn-20 deadline, set `terminated=True`.
The policy must receive the current mask on every prediction. Invalid masked
requests receive the documented unchanged-state penalty for generic checkers;
the evaluator treats any such request as an error. The engine's rules are
unchanged, and this observation contract accepts only the canonical scenario.

Run the verified victory script with `uv run --locked python -m debug.cli --trace initial-victory`. It prints the opening state and every action, event, and resulting state. `--trace melee-only-defeat` and `--trace initial-timeout` select the other named scripts. For a custom action list, use `--actions path/to/actions.json --scenario initial-siege`; the JSON file is an array of objects such as `{"kind":"move","unit_id":0,"destination":[3,2]}`.

For a headless visual frame, `DebugRenderer` in `render.debug_renderer` accepts a `Game.snapshot()` plus optional last action/events. `render_rgb_array(snapshot)` returns a `uint8` RGB array shaped `(height, width, 3)` (default 700×1100×3). `save_png(snapshot, path)` writes only to an explicit caller-supplied `.png` path; no render method opens a window or saves by default.

The HUD's unit detail is display-only. Each action explicitly names its unit, and `Game.legal_actions()` is recomputed across all eligible units after every action. There is no required unit order: an agent can move unit 0 one hex, move unit 2, then spend unit 0's remaining movement point before `EndTurn`. The renderer's `selected_unit_id` only chooses which unit to inspect or highlight; it does not select or lock a unit for gameplay.

To create and inspect a self-contained replay, run `mkdir -p outputs`, then `uv run --locked python -m replay.cli --trace initial-victory --save-record outputs/victory.json --frame 0:outputs/opening.png --frame 12:outputs/victory.png`. Recheck it in a fresh process with `uv run --locked python -m replay.cli --input outputs/victory.json`. Frame index 0 is the opening state; index *N* follows action *N−1*. Output files are ignored by Git. For a repeatable render-free speed check, use `uv run --locked python -m replay.benchmark --episodes 500`.
