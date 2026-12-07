# Concentrate-defender retraining: defender mix and imitation

This experiment restarts both seeds from their passed **stage-2 concentrate-city**
checkpoints, before the unsuccessful stage-3 runs. It reuses the frozen v4 map
suite. For concentrate-defender training episodes, the scripted opponent is
selected once per episode: 67% `heal_until_full`, 33% `aggressive`. The first
policy attacks the lowest-HP adjacent enemy only when at full HP; otherwise it
ends its turn and heals. The other three tactics keep their existing behavior.

Both PPO runs retain 10% each of `heal`, `finish`, and `concentrate_city`, and
use 70% `concentrate_defender`. Seed 0 starts PPO directly. Seed 1 first does
256 masked behavioral-cloning updates on verified capture demonstrations,
using the same 10/10/10/70 tactic mix and a smaller 3e-5 learning rate. The
supervised updates change actor/shared-network weights; the Adam moments are
cleared before PPO starts. No test-split maps are used.

`training_resources/tactical_city_attack/train-witnesses-v4.json` records
verified capture trajectories for all 240 training cases. All 60
concentrate-defender trajectories were checked under **both** defender scripts.
They kill the defender before its first turn. This establishes feasible
training targets; it does not prove the trained policy will imitate them.

Run from the repository root. Paste **one complete command** into each of two
Terminal windows; these are terminal commands, not lines to paste into a shell
script. `caffeinate` keeps macOS awake while that process runs. Both jobs may
share MPS simultaneously; if GPU memory or throughput becomes a problem, run
them sequentially. These commands do not continue the old stage-3 runs.

Seed 0, PPO without supervised warm-up:

```sh
caffeinate -i uv run --locked --group rl python -m rl.tactical_defender_train --seed 0 --checkpoint outputs/rl/tactical-curriculum-v4-20261023/seed0/stage-2-concentrate_city/checkpoints/latest.zip --suite training_resources/tactical_city_attack/suite-v4.json --witnesses training_resources/tactical_city_attack/train-witnesses-v4.json --output outputs/rl/tactical-defender-mix-v1/seed0 --device mps --warmup-updates 0 --ppo-steps 245760 --eval-every 12288
```

Seed 1, supervised warm-up followed by PPO in the same command:

```sh
caffeinate -i uv run --locked --group rl python -m rl.tactical_defender_train --seed 1 --checkpoint outputs/rl/tactical-curriculum-v4-20261023/seed1/stage-2-concentrate_city/checkpoints/latest.zip --suite training_resources/tactical_city_attack/suite-v4.json --witnesses training_resources/tactical_city_attack/train-witnesses-v4.json --output outputs/rl/tactical-defender-mix-v1/seed1 --device mps --warmup-updates 256 --ppo-steps 245760 --eval-every 12288
```

If interrupted after the run has saved `checkpoints/latest.zip`, rerun the
*same* command with `--resume` appended. Do not replace `--checkpoint` with
`latest.zip`: that flag always identifies the immutable stage-2 parent.

At every validation checkpoint, read `validation/step-*.json` or the compact
`counts` in `manifest.json`. The five groups are the three retained tactics,
`concentrate_defender:aggressive`, and
`concentrate_defender:heal_until_full`; each has deterministic and stochastic
capture counts out of 20. `checkpoints/selected.zip` is selected by the worst
group/mode count, then total captures; `latest.zip` is the final saved policy.
Two consecutive all-perfect validations stop early. At the cap, every count
must be at least 19/20 or the run ends `needs_review`. The selected and final
reports should be compared before deciding on more training. The test split
remains locked until model selection is finished.

The one-rollout CPU smoke runs are in `/private/tmp/civ-rl-defender-smoke-seed0-20261023`
and `/private/tmp/civ-rl-defender-smoke-seed1-20261023`; they only check that
the pipelines execute. Their capture rates are **not** a training result.
