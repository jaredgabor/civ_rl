# Tactical curriculum after heal

The curriculum trainer starts from each seed's **selected** heal-focus
checkpoint and runs `finish`, `concentrate_city`, then
`concentrate_defender`. A heal-focus run may be complete or intentionally
interrupted: its selected checkpoint must have a recorded 20/20 deterministic
and 20/20 stochastic heal validation score. Stop the heal process before
launching this curriculum so the two jobs do not contend for the same GPU.

Each stage samples training **episodes** from the v4 tactical library:

| Current tactic | Heal | Finish | Concentrate city | Concentrate defender |
| --- | ---: | ---: | ---: | ---: |
| Finish | 10% | 90% | — | — |
| Concentrate city | 10% | 10% | 80% | — |
| Concentrate defender | 10% | 10% | 10% | 70% |

Within a tactic, its 60 training maps are sampled uniformly. These are
episode-draw proportions, not guaranteed action counts: episodes can have
different lengths. The 20 validation maps per active tactic are evaluated
both deterministically and stochastically. Test maps are never used for
progression.

Each stage permits up to 245,760 actions (240 complete PPO rollouts), with
validation about every 12,288 actions. The baseline validation at the stage
start is recorded but does not count toward early stopping. Two **consecutive
post-training** checks with 20/20 captures in both modes on the current and
every earlier tactic pass the stage immediately, using the latest checkpoint.
At the cap, the final checkpoint passes if every active tactic has at least
19/20 in both modes. Otherwise the whole curriculum stops with status
`needs_review`; no later stage starts. There is no best-checkpoint selection
within a stage. All stages keep the heal policy/optimizer, reward, and
learning rate unchanged.

From the repository root, after stopping the heal runs, launch both seeds
with a fresh output directory:

```sh
caffeinate -i uv run --locked --group rl python -m rl.parallel_seeds \
  --trainer-module rl.tactical_curriculum_train --parent-option checkpoint \
  --max-concurrent 2 --device mps \
  --log-dir outputs/rl/tactical-curriculum-v4-20261023/launcher-logs \
  --run 0 outputs/rl/tactical-heal-v4-20261023/seed0/checkpoints/selected.zip outputs/rl/tactical-curriculum-v4-20261023/seed0 \
  --run 1 outputs/rl/tactical-heal-v4-20261023/seed1/checkpoints/selected.zip outputs/rl/tactical-curriculum-v4-20261023/seed1 \
  -- --suite training_resources/tactical_city_attack/suite-v4.json \
  --max-steps 245760 --eval-every 12288
```

Each seed's `manifest.json` summarizes completed stages and any review stop.
Each `stage-N-TAC/manifest.json` records the gate reason and final counts;
`validation/step-*.json` contains every per-tactic report. `checkpoints/latest.zip`
is the checkpoint handed to the next stage. The launcher writes logs and
`summary.json` under `launcher-logs/`.

If the launcher is interrupted, rerun each incomplete seed directly with the
same arguments plus `--resume`, using its original output directory. Do not
resume a run whose root manifest says `needs_review` without first examining
its reports. Example for seed 0:

```sh
caffeinate -i uv run --locked --group rl python -m rl.tactical_curriculum_train \
  --seed 0 \
  --checkpoint outputs/rl/tactical-heal-v4-20261023/seed0/checkpoints/selected.zip \
  --suite training_resources/tactical_city_attack/suite-v4.json \
  --output outputs/rl/tactical-curriculum-v4-20261023/seed0 \
  --max-steps 245760 --eval-every 12288 --device mps --resume
```
