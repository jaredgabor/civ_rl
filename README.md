# Civ-RL

A small Civilization-inspired tactical combat simulator for studying reinforcement learning.

The deterministic siege engine and its first 6×6 benchmark are implemented. Visualization and RL integration remain later milestones. See the [implementation plan](IMPLEMENTATION_PLAN.md), [ordered tickets](IMPLEMENTATION_TICKETS.md), and [progress log](IMPLEMENTATION_PROGRESS.md).

Set up the locked environment with `uv sync --locked`. Run tests with `uv run --locked pytest`, lint with `uv run --locked ruff check .`, and check formatting with `uv run --locked ruff format --check .`.

Run the verified victory script with `uv run --locked python -c 'from engine.traces import INITIAL_VICTORY_TRACE, play_trace; game = play_trace(INITIAL_VICTORY_TRACE); print(game.state.outcome.value, game.state.turn, len(game.events))'`. It prints `city_captured 3 22`. The named melee-only defeat and 20-turn timeout scripts live in `engine/traces.py`; text logging and graphics come later.
