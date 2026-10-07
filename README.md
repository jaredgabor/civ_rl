# Civ-RL

A small Civilization-inspired tactical combat simulator for studying reinforcement learning.

The deterministic siege engine and its first 6×6 benchmark are implemented. Visualization and RL integration remain later milestones. See the [implementation plan](IMPLEMENTATION_PLAN.md), [ordered tickets](IMPLEMENTATION_TICKETS.md), and [progress log](IMPLEMENTATION_PROGRESS.md).

Set up the locked environment with `uv sync --locked`. Run tests with `uv run --locked pytest`, lint with `uv run --locked ruff check .`, and check formatting with `uv run --locked ruff format --check .`.

Run the verified victory script with `uv run --locked python -m debug.cli --trace initial-victory`. It prints the opening state and every action, event, and resulting state. `--trace melee-only-defeat` and `--trace initial-timeout` select the other named scripts. For a custom action list, use `--actions path/to/actions.json --scenario initial-siege`; the JSON file is an array of objects such as `{"kind":"move","unit_id":0,"destination":[3,2]}`. Graphics and RL integration come later.
