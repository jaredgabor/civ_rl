# D06: checkpoint continuation and reward contract

Status: implemented and preflighted, 2026-10-20. No defended training run was started.

## Migration decision

D05 assigned garrison occupancy and effective city defense to the two existing
14-wide city-feature slots. Tile, unit, city, global, candidate, and action-space
tensor shapes are unchanged from EA08. The action key and candidate descriptor
formats also remain unchanged; the observation/schema, candidate-action, and
candidate-snapshot versions advanced because their meanings changed. This is
an **exact policy-and-optimizer continuation**, not a weight-copy adapter.

`rl.defended_transfer.load_defended_continuation` accepts only a completed EA08
entity-attention pilot's `selected.zip`, verifies its manifest and selection,
requires a populated optimizer, checks source/target spaces, loads with the
same environment count, and compares policy/optimizer hashes and step/update
counters before returning a model. Its receipt records checkpoint, manifest,
and selection hashes; model metadata; both schema contracts; reward parameters;
source/target seeds; selected/cumulative steps; and training-state identities.
It does not train or alter the checkpoint. A subsequent trainer must use a new
run directory and `reset_num_timesteps=False`. The rollout and RNG trajectory
restart, so this is **not** bitwise continuation of an EA08 run.

Real selected-checkpoint preflight with one seeded 6×6 warrior-defender setup:

| EA08 seed | Selected step | Updates | Checkpoint SHA-256 prefix | Policy/optimizer unchanged after load |
| --- | ---: | ---: | --- | --- |
| 0 | 403,456 | 3,940 | `41ed4fdd14bd` | Yes |
| 1 | 512,000 | 5,000 | `70b8f2d0a321` | Yes |

The standalone audit command (no training) is:

```sh
uv run --locked python -m rl.defended_transfer \
  --checkpoint outputs/rl/ea08-variable-training-20261020/seed0-retry2/pilot/checkpoints/selected.zip \
  --scenario-seed 73 --target-seed 100
```

`--receipt PATH` saves the audit JSON if desired. D07 should embed the receipt
in each new defended training manifest and adapt its target environment from
this fixed proof setup to the accepted defended/non-defended scenario mixture.

## Reward decision

Retain reward contract v3 and `turn-damage-v2` for the first defended pilot.
City capture remains the terminal objective, with the existing earlier-turn
bonus; turn-limit outcomes retain city-damage partial credit. Potential shaping
still depends only on city HP. A defender phase is inside one attacker decision,
and terminal discount compensation counts **attacker decisions**, not hidden
defender actions. Unit damage alone therefore produces no positive task or
shaping reward. This avoids an immediate incentive to farm defender damage;
all-attacker loss still has the existing terminal penalty. Garrison stalemates
and unnecessary attacker losses may nevertheless make learning difficult. D07
should report them separately before proposing any new reward version.

Historical EA08 checkpoints remain loadable for non-defended evaluation and
same-environment training continuation through the narrow v5→v6 entity-schema
compatibility rule. Non-defended maps keep reward contract v3. This does not
retroactively relabel old replay sidecars as v6; new evaluations produce new
sidecars under the current contract.

Validation: 427 full-suite tests passed, including a bounded PPO optimizer
update from the transferred state. Repository-wide Ruff lint/format and diff
checks passed. A single deterministic canonical evaluation of each historical
checkpoint captured the city (1/1 each); this is a load/behavior smoke, not a
new performance estimate.
