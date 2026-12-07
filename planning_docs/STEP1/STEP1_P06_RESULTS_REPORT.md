# Step 1 P06 confirmation results

Status: complete. The frozen Step 1 placement experiment met its proposed
milestone for all three training seeds. P07 has not started.

The confirmation used the accepted suite digest
`7202ad769defe1cec856b88df3ae6d365f40082000351253521dbf0ecc71f098`,
the frozen 10% canonical / 90% placement training mixture,
`turn-damage-v2`, the 36-feature observation, the 115-action catalog, and the
unchanged MaskablePPO configuration. Seed 0 continued its accepted pilot;
seeds 1 and 2 started from independent untrained initializations.

## Training and checkpoint freeze

Each seed reached 990,208 cumulative actions. Seed 0 added 740,352 actions to
its 249,856-action smoke/pilot history; seeds 1 and 2 each trained for 990,208
actions from scratch. No run stopped for time and no policy requested an
invalid action.

| Seed | Selected step | Selected placement validation | Selected canonical validation | SHA-256 |
| ---: | ---: | ---: | ---: | --- |
| 0 | 902,144 | 95/96 deterministic; 188/192 stochastic | 1/1; 50/50 | `6ef7e7dca31296459be11933b0689619f4cdbff6500efb6cfe3242d696ecc33e` |
| 1 | 802,816 | 93/96 deterministic; 191/192 stochastic | 1/1; 50/50 | `aae3e526947cee500e016817dbd4b66a4bf2f0346f4e99f96c0fa0b29eeec7d9` |
| 2 | 953,344 | 96/96 deterministic; 189/192 stochastic | 1/1; 50/50 | `b4e45e77604f38dc6a6db497f42dded86ecf9d6d077a630c77df44178655a9c5` |

The three checkpoint hashes and selector scores were recorded in
`outputs/rl/step1-p05-preflight-20261013/frozen-checkpoints.json` before either
reserved final bank was opened. The checkpoints at the final training step
were not silently substituted: at step 990,208, seeds 0/1/2 respectively
scored 92/96, 91/96, and 91/96 deterministic placement captures, and 191/192
stochastic captures each. All three latest checkpoints retained 1/1 and 50/50
canonical validation captures.

## One-time held-out final results

The placement-final bank contains 192 unseen layouts with one deterministic
episode and five reserved stochastic samples per layout. The canonical-final
bank contains one deterministic and 200 reserved stochastic episodes.

| Seed | Placement deterministic | Placement stochastic | Canonical deterministic | Canonical stochastic | Milestone |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 191/192 (99.48%) | 955/960 (99.48%) | 1/1 | 200/200 (100%) | Pass |
| 1 | 187/192 (97.40%) | 956/960 (99.58%) | 1/1 | 198/200 (99%) | Pass |
| 2 | 187/192 (97.40%) | 958/960 (99.79%) | 1/1 | 198/200 (99%) | Pass |

The layout-cluster 95% intervals for stochastic placement capture were
98.85%–99.90% for seed 0, 99.17%–99.90% for seed 1, and 99.48%–100% for seed
2. Conditional on capture, mean turns/actions were 4.63/21.94 deterministic
and 5.05/24.11 stochastic for seed 0; 6.02/24.16 and 6.51/26.95 for seed 1;
and 4.90/23.30 and 5.31/25.87 for seed 2.

Distance-stratum capture rates also cleared the separate 80% requirement in
both modes:

| Seed | Distance 2 det / stochastic | Distance 3 det / stochastic | Distance 4+ det / stochastic |
| ---: | ---: | ---: | ---: |
| 0 | 63/64 (98.44%) / 316/320 (98.75%) | 64/64 / 319/320 (99.69%) | 64/64 / 320/320 |
| 1 | 62/64 (96.88%) / 318/320 (99.38%) | 63/64 (98.44%) / 320/320 | 62/64 (96.88%) / 318/320 (99.38%) |
| 2 | 61/64 (95.31%) / 319/320 (99.69%) | 63/64 (98.44%) / 320/320 | 63/64 (98.44%) / 319/320 (99.69%) |

All three seeds therefore exceed every proposed point-estimate threshold, not
merely the required two of three. The final outcomes were not used to tune,
reselect, or continue any checkpoint.

## Corresponding untrained baselines

Each seed's exact untrained initialization was evaluated over the same final
banks after trained checkpoints were frozen. Every untrained initialization
captured 0/192 deterministic and 1/960 stochastic placement cases, and 0/1
deterministic and 0/200 stochastic canonical cases. The trained improvement is
therefore large for every seed and mode; it is not an artifact of a favorable
random initialization.

## Integrity and budget audit

Across the full recorded training histories, seed 0 completed 29,964 episodes
(27,923 captures), seed 1 completed 24,809 (22,264 captures), and seed 2
completed 25,453 (23,074 captures). Training sampled only the `train` and
`canonical` splits. All action-kind counts matched episode length and every
episode remained within the 140-action bound.

Optimizer diagnostics, progress values, and selected model parameters were
finite. The maximum discounted-task/outcome-score error was `2.22e-16`; the
maximum complete-episode shaping telescope error was `8.61e-16`. Training and
all final evaluations recorded zero invalid policy requests. A fresh process
verified a deterministic distance-4+ final success replay for every selected
checkpoint without loading the suite.

The shared ledger finished with 2,970,624 of 3,000,000 training actions used
and 6,776.58 of 10,800 charged seconds used. It contains 29 complete runs, no
active or incomplete run, and retains 29,376 actions and 4,023.42 seconds.
Bulk checkpoints, reports, cases, and replays remain under the ignored
`outputs/rl/step1-p05-preflight-20261013/` tree.

## Interpretation and boundary

This result establishes robust generalization within the accepted
`open-siege-placements-v1` family: one policy per seed handles unseen compact
three-unit placements on open 6×6 maps while retaining the original canonical
opening. It does not establish performance with terrain, walls, enemy units,
larger armies, arbitrary formations, or self-play. The final cases are now
consumed and must not be reused as a tuning set for a follow-up experiment.

P06 is complete. P07 remains the next ticket for the polished results and
handoff document, reproducible command presentation, representative rendered
frames, limitations, and next recommendation.
