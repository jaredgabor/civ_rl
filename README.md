# Civ-RL

A small Civilization-inspired tactical combat simulator for studying reinforcement learning.

The deterministic siege engine and its first 6×6 benchmark are implemented. Visualization and RL integration remain later milestones. See the [implementation plan](IMPLEMENTATION_PLAN.md), [ordered tickets](IMPLEMENTATION_TICKETS.md), and [progress log](IMPLEMENTATION_PROGRESS.md).

Set up the locked environment with `uv sync --locked`. Run tests with `uv run --locked pytest`, lint with `uv run --locked ruff check .`, and check formatting with `uv run --locked ruff format --check .`.

Run the verified victory script with `uv run --locked python -m debug.cli --trace initial-victory`. It prints the opening state and every action, event, and resulting state. `--trace melee-only-defeat` and `--trace initial-timeout` select the other named scripts. For a custom action list, use `--actions path/to/actions.json --scenario initial-siege`; the JSON file is an array of objects such as `{"kind":"move","unit_id":0,"destination":[3,2]}`. Graphics and RL integration come later.

For a headless visual frame, `DebugRenderer` in `render.debug_renderer` accepts a `Game.snapshot()` plus optional last action/events. `render_rgb_array(snapshot)` returns a `uint8` RGB array shaped `(height, width, 3)` (default 700×1100×3). `save_png(snapshot, path)` writes only to an explicit caller-supplied `.png` path; no render method opens a window or saves by default. RL integration remains a later milestone.

The HUD's unit detail is display-only. Each action explicitly names its unit, and `Game.legal_actions()` is recomputed across all eligible units after every action. There is no required unit order: an agent can move unit 0 one hex, move unit 2, then spend unit 0's remaining movement point before `EndTurn`. The renderer's `selected_unit_id` only chooses which unit to inspect or highlight; it does not select or lock a unit for gameplay.
