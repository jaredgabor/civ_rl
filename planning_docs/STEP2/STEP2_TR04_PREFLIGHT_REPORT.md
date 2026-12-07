# Step 2 TR04 preflight and freeze report

Date: 2026-10-14

## Outcome

TR04 passes. The accepted terrain family, observation/action/reward boundary,
evaluation banks, checkpoint lifecycle, and renderer are ready for the staged
TR05 learning experiment. This preflight did not begin the 250,000-action pilot.

The frozen suite identities remain:

- Step 2 terrain: `96e27dd1e4867ef2c1002da4207bac51395da80959ccb0f1044e003c6013a271`
- Step 1 placement: `7202ad769defe1cec856b88df3ae6d365f40082000351253521dbf0ecc71f098`

The experiment cap remains 2,000,000 training actions and 10,800 charged
seconds. The TR04 ledger used 10,240 actions and 142.65 seconds, leaving
1,989,760 actions and 10,657.35 seconds for later approved stages.

## Reference and contract audit

All 336 admitted layouts captured under their independently saved reference
witnesses. A second audit replayed all 7,232 witness actions through
`CivSiegeEnv`, not directly through internal engine mutation:

| Check | Result |
| --- | ---: |
| Accepted layouts | 336 |
| Layouts per profile | 84 |
| Legal moves / melee / ranged / end turns | 1,929 / 336 / 2,352 / 2,615 |
| Masked witness requests | 0 |
| Deliberate invalid-action unchanged-state checks | 4/4 |
| Maximum discounted task identity error | 2.22e-16 |
| Maximum discounted shaping telescope error | 1.11e-16 |

Every audited opening produced a finite 193-value observation and the expected
terrain identity. Unit/city slots and the 115-action catalog remain unchanged.

## Untrained baseline

One independently initialized seed-0 v3 policy was evaluated on every Step 2
validation bank before training:

| Bank | Deterministic | Stochastic | Total |
| --- | ---: | ---: | ---: |
| Terrain (48 layouts, two samples/layout) | 0/48 | 0/96 | 0/144 |
| Open regression (48 layouts, one sample/layout) | 0/48 | 0/48 | 0/96 |
| Canonical (25 samples) | 0/1 | 0/25 | 0/26 |

The floor is therefore unambiguously zero capture across all three families.
The stochastic terrain baseline sometimes damaged the city (mean timeout HP
96.77), so later learning comparisons should use capture and per-layout
metrics rather than treating any damage as success.

## PPO smoke and reload

The seed-0 smoke used the frozen 75% terrain / 20% open / 5% canonical mixture
and the normal PPO configuration.

| Measure | Result |
| --- | ---: |
| Requested / completed actions | 10,240 / 10,240 |
| Optimizer updates | 100 |
| Completed training episodes | 92 |
| Invalid policy requests | 0 |
| Training throughput, excluding evaluation | 684.34 actions/s |
| Training / evaluation / total seconds | 14.96 / 77.44 / 92.72 |
| Finite parameter tensors | 12/12 |
| Changed parameter tensors | 12/12 |

Initialization and step 10,240 both scored 0/48 deterministic and 0/96
stochastic terrain captures, 0/96 open-regression captures, and 0/26 canonical
captures. The tie correctly retained the earlier step-0 checkpoint. This is a
systems smoke, not evidence for or against learnability.

A fresh process loaded `latest.zip` using manifest v3 and reproduced 0/48
deterministic terrain captures. It reached zero city HP without capture on two
layouts, demonstrating that the report retains the ranged-unit edge case rather
than misclassifying it as success.

## Render and replay review

The saved mixed-terrain deterministic failure replay independently verified at
117 actions and rendered both its opening and turn-limit state. Hills,
mountains, rivers, units, city, last action, events, and HUD status were all
legible. The terminal unit at the top map edge sits close to the frame boundary;
this is cosmetic and does not affect state or replay fidelity.

Review artifacts are under ignored
`outputs/rl/step2-tr04-preflight-20261014/`, including:

- `audit.json`
- `experiment.json`
- `untrained-terrain/`, `untrained-open/`, and `untrained-canonical/`
- `smoke-seed0/`
- `reload-latest-terrain-deterministic/`
- `mixed-failure-opening.png` and `mixed-failure-terminal.png`

## Cost review and frozen TR05 recommendation

At the measured training rate, 2,000,000 actions require roughly 49 minutes of
optimizer/rollout time. Full validation dominated this short run: one complete
three-bank sweep cost about 39 seconds. Approximately 40–42 scheduled sweeps
across two near-990k runs would add about 26–28 minutes. Checkpoint I/O, the
250k review boundary, fresh reloads, and final banks still leave substantial
headroom below the three-hour cap on this machine.

Proceed with the plan's staged seed-0 pilot only after review. Do not interpret
the 10k smoke as the pilot, weaken retention gates, use final banks, or change
the reward/observation/mixture based on these zero-capture results.

## Reproduction commands

Run the complete contract/checkpoint audit:

```sh
uv run --locked --group rl python -m rl.terrain_preflight \
  --placement-suite outputs/rl/step1-p01-placements-v1-proposal/suite.json \
  --terrain-suite outputs/rl/step2-tr01-terrain-v1-proposal/suite.json \
  --witnesses outputs/rl/step2-tr01-terrain-v1-proposal/witnesses.json \
  --initial outputs/rl/step2-tr04-preflight-20261014/smoke-seed0/checkpoints/initial.zip \
  --latest outputs/rl/step2-tr04-preflight-20261014/smoke-seed0/checkpoints/latest.zip \
  --output outputs/rl/step2-tr04-preflight-20261014/audit-repeat.json
```

Inspect the representative replay without any suite file:

```sh
uv run --locked --group rl python -m replay.cli \
  --input outputs/rl/step2-tr04-preflight-20261014/smoke-seed0/validation/step-000010240/terrain/det-mixed-failure.json
```
