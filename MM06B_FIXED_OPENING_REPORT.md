# MM06B fixed-opening diagnostic — smoke handoff

2026-10-16. **Smoke complete; longer training is reserved for the user.**
MM06B as a whole remains in progress. No pilot/continuation or reserved
confirmation evaluation has been launched.

## Frozen setup

- Fresh seed-0 `candidate_scorer`; 100% original canonical open-plains opening.
- MM06 architecture, 193-value state, 256 candidate slots, reward v2, and
  default PPO configuration (4 environments × 256 steps per rollout).
- Separate experiment: `outputs/rl/mm06b-fixed-opening-20261016`.
- Cap: 500,736 total training actions and 3,600 charged seconds. Training
  reserves 120 seconds of available time for evaluation/wrap-up.
- Validation: one deterministic episode and 25 fixed stochastic seeds
  41000–41024, at initialization, approximately every 35,840 actions, and
  segment endpoints. Confirmation seeds 42000–42099 remain unused.
- Selection: stochastic capture rate, then fewer successful capture turns,
  then fewer successful capture actions; exact ties retain the earlier model.
- Automatic learning stop: two consecutive distinct evaluated checkpoints
  each win deterministically and achieve at least 23/25 stochastic captures.
  Re-evaluating a resumed checkpoint cannot count as a second success.
- Six frozen script-prefix states probe legal attack logits/probabilities.
  Their trace, scenario digest, and seed are stored in the protocol manifest.
  They are diagnostic inputs, never demonstrations supplied to training.

The new `--fixed-opening-diagnostic` flag activates this protocol. Resume
validates the protocol, model, configuration, and validation seeds; it preserves
the selected checkpoint and learning-gate history. The flag is optional and
does not change historical training selection behavior.

## Smoke outcome

| Measure | Result |
| --- | ---: |
| Training actions | 10,240 |
| Optimizer updates | 100 |
| Completed training episodes | 85 |
| Training captures | 0 |
| Invalid actions | 0 |
| Elapsed smoke time | 37.12 seconds |
| Training throughput | 394.9 actions/second |
| Final deterministic captures | 0/1 |
| Final stochastic captures | 0/25 |
| Final stochastic mean timeout city HP | 93.6 |

All 16 parameter tensors changed and remained finite. The checkpoint reloaded
in a fresh process with 10,240 timesteps and 100 optimizer updates; it reproduced
deterministic gameplay metrics and all probe values. Timing fields were excluded
from the gameplay comparison. Training logs were finite, completed-episode
reward identities passed, and saved candidate sidecars passed replay audits.

At initialization the deterministic policy damaged the city but did not capture
it. After the smoke it made no deterministic attacks. Attack probability mass
fell at all six fixed probe states (for example, 6.67% → 2.76% at the first
state). This warrants watching during continuation; the smoke establishes
correct execution, not successful learning. Neither evaluated checkpoint won,
so `selected.zip` remains step 0. **Continue from `latest.zip`, which is step
10,240.**

Ledger after smoke and reload audit: 10,240 actions and 42.68 seconds charged;
490,496 actions and 3,557.32 seconds remain. The reload charge includes a
conservative five-second allowance for an initial audit that incorrectly
compared wall-clock fields before repeating the gameplay-only comparison.

## Commands for user-run training

Run from the repository root. All output directories must be new and inside
the experiment directory. `--steps` means **additional** actions, not a
cumulative target. No suite arguments are needed: their absence selects the
original fixed opening.

Continue to the first review endpoint, 249,856 cumulative actions:

```sh
cd /Users/jaredgabor/src/civ_rl
uv run --locked --group rl python -m rl.train \
  --seed 0 --steps 239616 \
  --resume-from outputs/rl/mm06b-fixed-opening-20261016/smoke/checkpoints/latest.zip \
  --output outputs/rl/mm06b-fixed-opening-20261016/pilot \
  --model-family candidate_scorer --fixed-opening-diagnostic \
  --reward-preset turn-damage-v2 --eval-every 35840 \
  --stage mm06b-pilot \
  --experiment-root outputs/rl/mm06b-fixed-opening-20261016 \
  --experiment-max-actions 500736 --experiment-max-seconds 3600
```

The command automatically saves checkpoints, validation reports, probes, and
the budget charge. Inspect `pilot/manifest.json`: `stopped_for_success` reports
the learning gate, while `result.stopped_for_time` reports a time stop.

**Only if the pilot reaches exactly 249,856 cumulative actions, has not passed
the learning gate, and has time remaining**, extend to 500,736 cumulative:

```sh
uv run --locked --group rl python -m rl.train \
  --seed 0 --steps 250880 \
  --resume-from outputs/rl/mm06b-fixed-opening-20261016/pilot/checkpoints/latest.zip \
  --output outputs/rl/mm06b-fixed-opening-20261016/continuation \
  --model-family candidate_scorer --fixed-opening-diagnostic \
  --reward-preset turn-damage-v2 --eval-every 35840 \
  --stage mm06b-continuation \
  --experiment-root outputs/rl/mm06b-fixed-opening-20261016 \
  --experiment-max-actions 500736 --experiment-max-seconds 3600
```

Do not repeat the pilot from the smoke checkpoint: that would branch the
lineage and spend extra budget. If a run stops early for time, review its actual
cumulative count and remaining budget before issuing another command. If the
learning gate passes, move to selected-checkpoint confirmation instead of
continuing training. Reserved confirmation and the final learning report are
remaining MM06B work; successful fixed-map learning would still require later
testing on varied placements.

## Code validation

Focused protocol/training tests: 7 passed, covering selection order, distinct
checkpoint gates, frozen probes, unchanged RNG state, probability/logit
agreement, actual checkpoint continuation, and incompatible-protocol rejection.
Full regression: 299 passed. Ruff lint/format and diff checks passed.
