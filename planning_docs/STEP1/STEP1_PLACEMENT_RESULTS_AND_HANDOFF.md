# Step 1 varied-placement results and handoff

Status: complete (P07). Step 1 met its milestone; Step 2 has not started.

## Outcome

Masked PPO learned the accepted `open-siege-placements-v1` task. Each of three
independently trained policies controlled the same two warriors and one slinger
across all 192 held-out placement layouts, while retaining the original fixed
opening. The policies were frozen using validation data before the final banks
were opened. Final results did not guide checkpoint selection or further
training.

The accepted suite digest is
`7202ad769defe1cec856b88df3ae6d365f40082000351253521dbf0ecc71f098`.
Training used the 36-feature observation, 115-action catalog, legal-action
mask, `turn-damage-v2` reward, and a 90% placement / 10% canonical mixture.
Each seed reached 990,208 cumulative actions.

## Held-out performance

Every row below is one policy evaluated across the complete final layout bank.
Results are not pooled across training seeds. Deterministic evaluation uses one
greedy rollout per layout; stochastic evaluation uses five fixed policy-sampling
seeds per layout.

| Training seed | Placement deterministic | Placement stochastic | Original opening deterministic | Original opening stochastic | Result |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 191/192 (99.48%) | 955/960 (99.48%) | 1/1 | 200/200 | Pass |
| 1 | 187/192 (97.40%) | 956/960 (99.58%) | 1/1 | 198/200 | Pass |
| 2 | 187/192 (97.40%) | 958/960 (99.79%) | 1/1 | 198/200 | Pass |

The layout-cluster 95% intervals for stochastic placement capture are
98.85%–99.90%, 99.17%–99.90%, and 99.48%–100% for seeds 0–2. These intervals
resample whole layouts, keeping the five correlated samples for a layout
together.

All three policies exceeded 95% in deterministic and stochastic evaluation for
each starting-distance stratum. The weakest distance result was seed 2 at
distance 2: 61/64 deterministic captures (95.31%). Seed 0 was fastest on
average, capturing in 4.63 turns / 21.94 actions deterministically and 5.05
turns / 24.11 actions stochastically. Corresponding values were 6.02 / 24.16
and 6.51 / 26.95 for seed 1, and 4.90 / 23.30 and 5.31 / 25.87 for seed 2.

Geometry tags provide diagnostics rather than balanced benchmark strata. The
lowest deterministic direction-sector rate was 90% (18/20, seed 1); the lowest
deterministic city-location rate was 88.89% for corner cities (24/27, seed 2).
The weakest stochastic edge-start cell was 93.33% (14/15, seed 2). These small,
nonuniform cells should not be read as precise subgroup estimates. Full counts,
intervals, turns, actions, deaths, and timeout damage remain in each saved
`report.json`.

Each seed's corresponding untrained network captured 0/192 deterministic and
1/960 stochastic placement episodes. It also captured 0/1 deterministic and
0/200 stochastic canonical episodes. The improvement is therefore present for
every initialization and evaluation mode.

## Frozen models and evidence

| Seed | Selected training step | Checkpoint SHA-256 |
| ---: | ---: | --- |
| 0 | 902,144 | `6ef7e7dca31296459be11933b0689619f4cdbff6500efb6cfe3242d696ecc33e` |
| 1 | 802,816 | `aae3e526947cee500e016817dbd4b66a4bf2f0346f4e99f96c0fa0b29eeec7d9` |
| 2 | 953,344 | `b4e45e77604f38dc6a6db497f42dded86ecf9d6d077a630c77df44178655a9c5` |

The manifest of hashes and selector scores is at
`outputs/rl/step1-p05-preflight-20261013/frozen-checkpoints.json`. Selected
models are under the corresponding `seed0-990208`, `seed1-990208`, and
`seed2-990208` directories. Final placement and canonical reports use the
`final-seedN-placement` and `final-seedN-canonical` names. The output tree is
intentionally ignored by Git because it contains large generated artifacts.

Seed 0 is used in the walkthrough below only because it supplies a concise
representative replay. It is not a new post-final model-selection decision;
all three frozen policies remain primary evidence.

## Representative success

Case `step1-placement_final-128-det` is an unseen distance-4+ layout. Seed 0's
greedy policy moves the slinger into range, advances both warriors, combines
ranged and melee attacks, and captures with a warrior on turn 5 after 21
actions. The verified engine replay digest is
`0bda4c4c573e8f1165125cebc3191976e50bcb0e48c5b7c5744b751bd2d93bdf`.

The rendered walkthrough is stored under
`outputs/rl/step1-p07-handoff-20261014/frames/`:

- `seed0-success-opening.png`: city and army begin on opposite sides.
- `seed0-success-coordination.png`: the slinger and two warriors have converged.
- `seed0-success-capture.png`: warrior 0 occupies the defeated city.

Reproduce and verify it in a fresh process:

```sh
uv run --locked --group rl python -m replay.cli \
  --input outputs/rl/step1-p05-preflight-20261013/final-seed0-placement/det-4+-success.json \
  --frame 0:outputs/rl/step1-p07-handoff-20261014/frames/seed0-success-opening.png \
  --frame 14:outputs/rl/step1-p07-handoff-20261014/frames/seed0-success-coordination.png \
  --frame 21:outputs/rl/step1-p07-handoff-20261014/frames/seed0-success-capture.png
```

## Representative failure

Case `step1-placement_final-136-det` is a deterministic distance-4+ seed 1
failure. The slinger oscillates between two tiles, both warriors remain far
from the city, no attack occurs, and the episode reaches turn 20 with the city
at 100 HP. Its replay digest is
`29ed6c402be5f54b8d7572cdd8e01e0ccdc135f4a4a589407642df0ced9ce4a4`.
This is an interpretable policy failure, not an illegal-action or engine error.

```sh
uv run --locked --group rl python -m replay.cli \
  --input outputs/rl/step1-p05-preflight-20261013/final-seed1-placement/det-4+-failure.json \
  --frame 0:outputs/rl/step1-p07-handoff-20261014/frames/seed1-failure-opening.png \
  --frame 61:outputs/rl/step1-p07-handoff-20261014/frames/seed1-failure-timeout.png
```

## Reproduce the protocol

Install the locked optional RL group and regenerate the accepted suite into a
new output directory:

```sh
uv sync --locked --group rl
uv run --locked --group rl python -m rl.placement_suite \
  --seed 20261013 \
  --output outputs/rl/reproduction-suite
```

Confirm that `suite.json` reports the accepted digest above before comparing
results. Evaluate a frozen model into a fresh directory as follows. Reopening
the final bank can reproduce the published result, but it must not be used to
tune a Step 2 policy.

```sh
uv run --locked --group rl python -m rl.placement_evaluate \
  --model outputs/rl/step1-p05-preflight-20261013/seed0-990208/checkpoints/selected.zip \
  --suite outputs/rl/step1-p01-placements-v1-proposal/suite.json \
  --bank placement_final \
  --mode all \
  --output outputs/rl/reproduced-seed0-placement-final

uv run --locked --group rl python -m rl.placement_evaluate \
  --model outputs/rl/step1-p05-preflight-20261013/seed0-990208/checkpoints/selected.zip \
  --suite outputs/rl/step1-p01-placements-v1-proposal/suite.json \
  --bank canonical_final \
  --mode all \
  --output outputs/rl/reproduced-seed0-canonical-final
```

The exact historical training lineage, validation checkpoints, budgets, and
continuation semantics are recorded in each run's `manifest.json`, the shared
`experiment.json`, and `planning_docs/STEP1/STEP1_P06_RESULTS_REPORT.md`. A new scientific run
should use a new experiment root and new final cases rather than overwrite or
extend these completed runs.

Run the repository checks with:

```sh
uv run --locked --group rl pytest
uv run --locked --group rl ruff check .
uv run --locked --group rl ruff format --check .
git diff --check
```

## What this result does and does not establish

It establishes that three independently trained policies generalize to unseen
city and compact-attacker placements within one strict family of fully visible,
open 6×6 maps. A policy can freely interleave actions among all eligible units;
the result is not based on a forced unit order. It also establishes retention
of the original fixed benchmark.

It does not establish routing over terrain or rivers, transfer to different
army compositions, combat against defending units, walls, fog of war, larger
maps, self-play, or broad robustness outside the generated family. Layout
coverage is finite and nonuniform, edge-start cells are small, and a few
greedy policies still fall into movement loops. The final banks are consumed;
future tuning requires new validation/final cases.

## Recommendation

Accept Step 1 as complete. Before adding terrain, implement and benchmark the
training/evaluation scheduling changes in `planning_docs/SPEEDUP/SPEEDUP_TRAINING_IMPLEMENTATION_PLAN.md`,
as already sequenced in `planning_docs/ROADMAP/NEXT_STEPS_ROADMAP.md`. Then write and review a
separate Step 2 plan that varies terrain using existing movement and
line-of-sight mechanics, extends the observation to expose terrain and river
edges, generates only reachable layouts, defines fresh held-out banks and
budgets, and retains both the varied-placement and original-opening regression
evaluations. No Step 2 engine, observation, training, or experiment work is
included in P07.
