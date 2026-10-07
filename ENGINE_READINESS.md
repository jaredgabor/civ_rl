# Engine readiness for the RL wrapper

Ticket T15 closes the deterministic engine/replay milestone. This is an audit
of the *passive, wall-less, single-city* benchmark, not a claim that active
defenders, walls, or terrain combat modifiers are implemented.

## Replay contract

`ReplayRecord` writes JSON schema version 1 and ruleset version 1. Every file
contains the complete scenario (dimensions, terrain, features, river edges,
unit/city placements, turn limit, and all rule values), seed, ordered typed
actions and events, terminal outcome, and complete final snapshot. The
SHA-256 digest covers canonical JSON for the saved events and final snapshot.
`load_record()` rejects malformed/unsupported records and replays all actions
through a fresh `Game` to compare events, snapshot, and outcome. The digest is
a consistency check, not a signature: a coherently rewritten valid episode
cannot be identified as tampered. Rule or event-schema changes require a
version bump and migration, not a silent reinterpretation.

`ReplayPlayer.step()` advances one recorded action; `seek(index)` rebuilds from
the scenario and seed (index 0 is the opening state). For short episodes this
simple approach avoids checkpoint complexity. The CLI verifies before it
prints events and can save caller-requested PNG frames without a GUI. Replays
and the engine do not import Gymnasium or training code; the CLI loads the
renderer only when a frame is requested.

## Readiness checklist

| Check | Evidence and status |
| --- | --- |
| Deterministic reset | `tests/test_game.py` and `tests/test_scenarios.py` compare seeded resets and repeat named traces; pass. |
| Legal-action discovery | `tests/test_actions.py` checks stable, pure enumeration; `tests/test_game.py` covers interleaved unit 0 → 2 → 0 actions; pass. The future fixed discrete catalog/mask is not yet implemented. |
| Invalid-action guarantee | `Game.apply()` validates before committing a copied state; rejection tests in `tests/test_game.py`, `tests/test_actions.py`, and `tests/test_move_resolver.py` check unchanged snapshots/history; pass. |
| State isolation | State/map copies and immutable snapshot tests (`tests/test_state.py`, `tests/test_entities.py`) plus render non-mutation tests (`tests/test_scene_renderer.py`, `tests/test_debug_renderer.py`) pass. |
| Explainable outcomes | Golden victory, melee-only all-dead defeat, and timeout traces (`tests/test_scenarios.py`) plus fresh-process replay tests (`tests/test_replay.py`) pass. The all-dead fixture has **no slinger**; it is not mislabeled as a loss from the normal benchmark. |
| Dependency boundary | `engine/` imports only standard library, NumPy, and its own modules. Replay uses the engine; optional CLI frame output imports rendering separately. No Gymnasium, GUI, or RL library is needed for replay. |
| Render-free throughput | On 2026-10-07, macOS 26.6.2 arm64, Python 3.13.15, `uv run --locked python -m replay.benchmark --episodes 500` ran the 12-action victory trace 500 times per sample (6,000 actions). Three samples: 5.410 s / 1,109 actions/s; 4.364 s / 1,375 actions/s; 5.050 s / 1,188 actions/s. These include game construction and `Game.apply`, exclude rendering, replay JSON, model inference, and training. |

Open risks: legal-action coverage is fixture-based, not a property-based proof;
training will need its own fixed action catalog and mask tests. Current
transition speed may matter when scaling to many PPO steps; profile the
*wrapped* environment before optimizing the engine. The digest detects
accidental/casual inconsistencies, not malicious tampering. Seeking is O(N)
actions and should be revisited only if episode length grows substantially.

The next implementation phase should specify the observation, stable
unit-specific action encoding (including `EndTurn`), a mask recomputed over
**all** eligible units after each step, rewards, and terminal/truncated mapping.
It should then compare a scripted baseline against PPO/MaskablePPO without
changing these engine mechanics to make training easier.
