# R06 reward experiment: three-seed confirmation

Completed 2026-10-13. This is Stage C of `RL_REWARD_EXPERIMENT_PLAN.md`,
following the [seed-0 pilot](R06_REWARD_SEED0_COMPARISON.md). The fixed
`initial-siege` map, engine, PPO settings, action mask, 36-feature observation,
50-game validation bank, checkpoint ranking, and 249,856-action training budget
were frozen. Seeds 1 and 2 were trained from fresh weights for both reward
presets in the same 10,240 + 239,616 action segments as seed 0. Within each
seed, the two presets began with identical parameter tensors. The selected
checkpoints were frozen before the reserved final bank was used.

## Result

The demonstration target was met: **3/3 `turn-damage-v2` training seeds** had
deterministic city capture and at least 90% stochastic capture on the reserved
200-episode bank. All three improved from 0/50 captures at initialization.
However, **3/3 matched `legacy` seeds met the same target**, and each selected
model captured in 200/200 final-bank samples. This experiment establishes that
masked PPO can learn the isolated-city task with the expanded observation; it
does **not** show a performance advantage from the new reward. The original
35-feature pilot remained 0/50, but differs in observation/network input and
is not a controlled reward comparison.

| Preset | Training seed | Selected step | Initial validation | Selected validation | Latest validation | Final capture (95% Wilson) | Final capture turn, mean / median | Final successful actions, mean / median | Deterministic replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 | 0 | 61,440 | 0/50 | 50/50 | 50/50 | 200/200 (98.1–100%) | 2.015 / 2 | 10.125 / 10 | turn 2, 10 actions |
| legacy | 0 | 112,640 | 0/50 | 50/50 | 49/50 | 200/200 (98.1–100%) | 2.035 / 2 | 10.120 / 10 | turn 2, 10 actions |
| v2 | 1 | 87,040 | 0/50 | 50/50 | 50/50 | 200/200 (98.1–100%) | 2.115 / 2 | 9.575 / 9 | turn 2, 9 actions |
| legacy | 1 | 35,840 | 0/50 | 50/50 | 50/50 | 200/200 (98.1–100%) | 2.050 / 2 | 9.325 / 9 | turn 2, 9 actions |
| v2 | 2 | 87,040 | 0/50 | 50/50 | 49/50 | 200/200 (98.1–100%) | 2.090 / 2 | 9.375 / 9 | turn 2, 9 actions |
| legacy | 2 | 61,440 | 0/50 | 50/50 | 50/50 | 200/200 (98.1–100%) | 2.050 / 2 | 9.305 / 9 | turn 2, 9 actions |

Each final row is 200 action-sampling episodes on the **same map and engine
seed 0**, with sampling seeds 20000–20199. The interval describes sampling
uncertainty for that selected policy on this map. It is not a confidence
interval for learning across training seeds or for other maps. Do not pool the
600 episodes per arm as 600 independent training attempts. The final bank was
used once per selected checkpoint and did not guide training or selection.

The selected validation step was earlier for v2 in seed 0 and for legacy in
seeds 1 and 2; all six reached 50/50 selected validation. Legacy's final-bank
conditional capture-turn/action means were slightly lower in seeds 1 and 2,
but all six distributions are concentrated on turn 2 and there are only three
training seeds. Neither checkpoint timing nor these small conditional
differences justify claiming one reward is superior. Native reward magnitudes
are intentionally not compared across presets.

## Behavior and failures

All six fresh-process deterministic replays captured on turn 2 and were
independently loaded and checked against the engine. The selected seed-0
policies used 10 actions; seeds 1 and 2 used 9. The final bank had **no
timeouts and no all-dead outcomes**, so final-bank timeout HP/damage
distributions and damage-at-timeout fractions are unavailable, not zero.
Some successful episodes transiently reached zero city HP before melee capture:
v2 counts were 2, 5, and 6 for seeds 0–2; legacy counts were 2, 7, and 7.

Across the 600 final-bank games per preset, action counts were:

| Preset | Move | Melee | Ranged | EndTurn |
| --- | ---: | ---: | ---: | ---: |
| v2 | 2,119 | 1,815 | 1,237 | 644 |
| legacy | 2,085 | 1,832 | 1,206 | 627 |

Two **latest**, non-selected validation checkpoints each had one timeout in
50 samples: legacy seed 0 (sampling seed 10006, final city HP 20, 96 actions)
and v2 seed 2 (sampling seed 10015, final city HP 40, 99 actions). Both
temporarily brought the city to zero HP without a melee capture. These
failures illustrate why latest and selected checkpoints are reported
separately; neither occurred in the selected checkpoints' final-bank samples.

Training diagnostics for all eight new Stage C segments were finite; the
trainer recorded zero invalid requests and no time-budget stops. For every
completed v2 training game, discounted task return equaled its outcome score
and discounted potential shaping summed to zero within numerical tolerance.
The same shaping identity held for the legacy games. All 1,200 final-bank
episodes used the intended seed range and had finite reward diagnostics;
the v2 return identities also held in final evaluation.

## Artifacts and reproducibility

Artifacts are ignored by Git under `outputs/rl/r06-seed0-20261013/`. The
[three-seed comparison](outputs/rl/r06-seed0-20261013/reward-three-seed-validation-comparison/comparison.md),
[curves](outputs/rl/r06-seed0-20261013/reward-three-seed-validation-comparison/curves.png),
and [machine-readable comparison](outputs/rl/r06-seed0-20261013/reward-three-seed-validation-comparison/comparison.json)
cover all 12 exactly matched checkpoint steps for six groups. Each
`{reward-v2,legacy}[-seedN]-{smoke-10240,pilot-249856}/` directory contains
its manifest, episode CSV, optimizer CSV, checkpoint files, selection record,
and per-episode validation reports. The seed-0 paths omit `-seed0`.

The per-seed manifests, selected checkpoints, final-bank per-episode metrics,
and verified deterministic replays are directly linked here:

| Preset / seed | Manifest | Frozen checkpoint | Final report | Deterministic replay |
| --- | --- | --- | --- | --- |
| v2 / 0 | [manifest](outputs/rl/r06-seed0-20261013/reward-v2-pilot-249856/manifest.json) | [selected.zip](outputs/rl/r06-seed0-20261013/reward-v2-pilot-249856/checkpoints/selected.zip) | [200 episodes](outputs/rl/r06-seed0-20261013/final-reward-v2-seed0-selected/report.json) | [capture](outputs/rl/r06-seed0-20261013/deterministic-reward-v2-seed0-selected/city_captured.json) |
| legacy / 0 | [manifest](outputs/rl/r06-seed0-20261013/legacy-pilot-249856/manifest.json) | [selected.zip](outputs/rl/r06-seed0-20261013/legacy-pilot-249856/checkpoints/selected.zip) | [200 episodes](outputs/rl/r06-seed0-20261013/final-legacy-seed0-selected/report.json) | [capture](outputs/rl/r06-seed0-20261013/deterministic-legacy-seed0-selected/city_captured.json) |
| v2 / 1 | [manifest](outputs/rl/r06-seed0-20261013/reward-v2-seed1-pilot-249856/manifest.json) | [selected.zip](outputs/rl/r06-seed0-20261013/reward-v2-seed1-pilot-249856/checkpoints/selected.zip) | [200 episodes](outputs/rl/r06-seed0-20261013/final-reward-v2-seed1-selected/report.json) | [capture](outputs/rl/r06-seed0-20261013/deterministic-reward-v2-seed1-selected/city_captured.json) |
| legacy / 1 | [manifest](outputs/rl/r06-seed0-20261013/legacy-seed1-pilot-249856/manifest.json) | [selected.zip](outputs/rl/r06-seed0-20261013/legacy-seed1-pilot-249856/checkpoints/selected.zip) | [200 episodes](outputs/rl/r06-seed0-20261013/final-legacy-seed1-selected/report.json) | [capture](outputs/rl/r06-seed0-20261013/deterministic-legacy-seed1-selected/city_captured.json) |
| v2 / 2 | [manifest](outputs/rl/r06-seed0-20261013/reward-v2-seed2-pilot-249856/manifest.json) | [selected.zip](outputs/rl/r06-seed0-20261013/reward-v2-seed2-pilot-249856/checkpoints/selected.zip) | [200 episodes](outputs/rl/r06-seed0-20261013/final-reward-v2-seed2-selected/report.json) | [capture](outputs/rl/r06-seed0-20261013/deterministic-reward-v2-seed2-selected/city_captured.json) |
| legacy / 2 | [manifest](outputs/rl/r06-seed0-20261013/legacy-seed2-pilot-249856/manifest.json) | [selected.zip](outputs/rl/r06-seed0-20261013/legacy-seed2-pilot-249856/checkpoints/selected.zip) | [200 episodes](outputs/rl/r06-seed0-20261013/final-legacy-seed2-selected/report.json) | [capture](outputs/rl/r06-seed0-20261013/deterministic-legacy-seed2-selected/city_captured.json) |

The final-bank reports each include a representative capture replay and
rendered frames. The fresh deterministic directories also contain report
JSON, readable action logs, and PNGs. These are outcome examples, not six
distinct map layouts. All twelve representative replays independently
verified against the engine.

The seed-1/2 training commands, each run once, were:

```sh
uv run --locked --group rl python -m rl.train --seed 1 --steps 10000 --eval-every 25000 --reward-preset turn-damage-v2 --experiment-root outputs/rl/r06-seed0-20261013 --stage reward-v2-seed1-smoke --output outputs/rl/r06-seed0-20261013/reward-v2-seed1-smoke-10240
uv run --locked --group rl python -m rl.train --seed 1 --steps 10000 --eval-every 25000 --reward-preset legacy --experiment-root outputs/rl/r06-seed0-20261013 --stage legacy-seed1-smoke --output outputs/rl/r06-seed0-20261013/legacy-seed1-smoke-10240
uv run --locked --group rl python -m rl.train --seed 1 --steps 239000 --eval-every 25000 --reward-preset turn-damage-v2 --experiment-root outputs/rl/r06-seed0-20261013 --stage reward-v2-seed1-pilot --resume-from outputs/rl/r06-seed0-20261013/reward-v2-seed1-smoke-10240/checkpoints/latest.zip --output outputs/rl/r06-seed0-20261013/reward-v2-seed1-pilot-249856
uv run --locked --group rl python -m rl.train --seed 1 --steps 239000 --eval-every 25000 --reward-preset legacy --experiment-root outputs/rl/r06-seed0-20261013 --stage legacy-seed1-pilot --resume-from outputs/rl/r06-seed0-20261013/legacy-seed1-smoke-10240/checkpoints/latest.zip --output outputs/rl/r06-seed0-20261013/legacy-seed1-pilot-249856
uv run --locked --group rl python -m rl.train --seed 2 --steps 10000 --eval-every 25000 --reward-preset turn-damage-v2 --experiment-root outputs/rl/r06-seed0-20261013 --stage reward-v2-seed2-smoke --output outputs/rl/r06-seed0-20261013/reward-v2-seed2-smoke-10240
uv run --locked --group rl python -m rl.train --seed 2 --steps 10000 --eval-every 25000 --reward-preset legacy --experiment-root outputs/rl/r06-seed0-20261013 --stage legacy-seed2-smoke --output outputs/rl/r06-seed0-20261013/legacy-seed2-smoke-10240
uv run --locked --group rl python -m rl.train --seed 2 --steps 239000 --eval-every 25000 --reward-preset turn-damage-v2 --experiment-root outputs/rl/r06-seed0-20261013 --stage reward-v2-seed2-pilot --resume-from outputs/rl/r06-seed0-20261013/reward-v2-seed2-smoke-10240/checkpoints/latest.zip --output outputs/rl/r06-seed0-20261013/reward-v2-seed2-pilot-249856
uv run --locked --group rl python -m rl.train --seed 2 --steps 239000 --eval-every 25000 --reward-preset legacy --experiment-root outputs/rl/r06-seed0-20261013 --stage legacy-seed2-pilot --resume-from outputs/rl/r06-seed0-20261013/legacy-seed2-smoke-10240/checkpoints/latest.zip --output outputs/rl/r06-seed0-20261013/legacy-seed2-pilot-249856
```

The final-bank commands, each run once after checkpoint selection, were:

```sh
uv run --locked --group rl python -m rl.evaluate --model outputs/rl/r06-seed0-20261013/reward-v2-pilot-249856/checkpoints/selected.zip --mode stochastic --bank final --experiment-root outputs/rl/r06-seed0-20261013 --output outputs/rl/r06-seed0-20261013/final-reward-v2-seed0-selected --render
uv run --locked --group rl python -m rl.evaluate --model outputs/rl/r06-seed0-20261013/legacy-pilot-249856/checkpoints/selected.zip --mode stochastic --bank final --experiment-root outputs/rl/r06-seed0-20261013 --output outputs/rl/r06-seed0-20261013/final-legacy-seed0-selected --render
uv run --locked --group rl python -m rl.evaluate --model outputs/rl/r06-seed0-20261013/reward-v2-seed1-pilot-249856/checkpoints/selected.zip --mode stochastic --bank final --experiment-root outputs/rl/r06-seed0-20261013 --output outputs/rl/r06-seed0-20261013/final-reward-v2-seed1-selected --render
uv run --locked --group rl python -m rl.evaluate --model outputs/rl/r06-seed0-20261013/legacy-seed1-pilot-249856/checkpoints/selected.zip --mode stochastic --bank final --experiment-root outputs/rl/r06-seed0-20261013 --output outputs/rl/r06-seed0-20261013/final-legacy-seed1-selected --render
uv run --locked --group rl python -m rl.evaluate --model outputs/rl/r06-seed0-20261013/reward-v2-seed2-pilot-249856/checkpoints/selected.zip --mode stochastic --bank final --experiment-root outputs/rl/r06-seed0-20261013 --output outputs/rl/r06-seed0-20261013/final-reward-v2-seed2-selected --render
uv run --locked --group rl python -m rl.evaluate --model outputs/rl/r06-seed0-20261013/legacy-seed2-pilot-249856/checkpoints/selected.zip --mode stochastic --bank final --experiment-root outputs/rl/r06-seed0-20261013 --output outputs/rl/r06-seed0-20261013/final-legacy-seed2-selected --render
```

The same six selected checkpoints were then evaluated deterministically with
`--mode deterministic --bank validation` and output names
`deterministic-<preset>-seed<seed>-selected`; this did not reuse the final bank.
The comparison CLI read the twelve smoke/pilot run directories above via
`--run preset:seed:directory`, charged its time to the same ledger, and found
no unmatched steps. Seed-0 exact commands are in the earlier report.

Stage C training provenance: source commit
`ce4e05d7defee03791deb18f50377e6a72c8d13c`, clean working tree,
`uv.lock` SHA-256
`df0c58a69e4f348a23a890f371c1d32778caa929bc2aeedd6d2ddd4e3bac7f39`,
Python 3.13.15, NumPy 2.5.3, Gymnasium 1.4.0, SB3/Contrib 2.9.0, and Torch
2.14.1. Config/observation/reward contracts are v2; action contract is v1.
The only matched-arm configuration difference is reward preset. Resumed
segments continue weights/optimizer state but restart rollout/RNG streams;
the schedule was identical for both arms.

The [shared ledger](outputs/rl/r06-seed0-20261013/experiment.json) now shows
**1,750,016 / 3,000,000** training actions and **3,061.53 / 7,200 seconds**
charged across the whole R06 experiment, with no active reservation. The
remaining budget is 1,249,984 actions and 4,138.47 seconds. No extra training
was done after seeing the final bank.

## Interpretation and next boundary

Stage C completes R06's original fixed-map learning demonstration for the new
reward, but it also shows the matched legacy reward succeeds just as reliably.
The matched arms isolate the reward-package difference under the 36-feature
observation and show no observed benefit here. Comparing either arm with the
original 35-feature pilot cannot isolate the effect of the added observation;
individual reward terms likewise need separate ablations. Nor does this test
terrain/map variation, active defenders, or city walls. Stop here for review;
R07's teaching walkthrough and any follow-up experiment should be scoped
separately.
