# R06 seed-0 pilot: 10,000-action check and 250,000-action pilot

Measured 2026-10-13 on the fixed `initial-siege` scenario. The preparation code
was committed as `60d107d`; both run manifests record that clean revision.
This report covers only R06 steps 1–2. The three-seed confirmation and held-out
200-game final bank have not been run.

## Run and budget accounting

| Segment | Requested additional actions | Actual additional actions | Cumulative seed-0 actions | Wall time | Completed games | Invalid requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| System check | 10,000 | 10,240 | 10,240 | 32.4 s | 87 | 0 |
| Pilot resumed from check's `latest.zip` | 239,000 | 239,616 | 249,856 | 452.0 s | 1,719 | 0 |

PPO finishes whole 1,024-action rollouts. The shared experiment ledger charged
249,856 actions and 484.35 seconds in total. It retains 2,750,144 actions and
6,715.65 seconds under the approved 3,000,000-action / 7,200-second caps. The
pilot inherited the prior selected checkpoint and validation rule. The weights
and optimizer continued, while rollout and sampling streams restarted; this is
not a bitwise continuation of an uninterrupted run.

The 10,000-action check updated weights 100 times, produced finite training
diagnostics, and reopened its latest checkpoint in a fresh process. The pilot
completed 2,340 further optimizer updates at 707 wrapped training actions/s
excluding validation. Across 246 logged progress rows, 1,464 checked optimizer
and return values were finite; invalid requests stayed at zero.

## What the policy did

Every one of the **1,806 completed training games** ended at the turn limit;
there were no captures. The city ended below 100 HP in 74 games, with a lowest
recorded final HP of 45, so the policy sometimes inflicted damage but never
completed the capture. A rolling training diagnostic became positive for
"reached zero HP while uncaptured," so this happened in at least one game.
The pilot's episode CSV retained only *final* zero-HP status; the exact count
of transient zero-HP games cannot be recovered from it. Per-game logging of
that flag was added after the pilot for future runs.

All 12 distinct validation checkpoints, from step 0 through step 249,856,
captured **0/50 stochastic games**; their deterministic rollouts also failed.
The table shows the main trend:

| Cumulative actions | Stochastic captures | Mean actions/game | Deterministic result |
| ---: | ---: | ---: | --- |
| 0 (untrained) | 0/50 | 106.00 | Turn limit |
| 10,240 | 0/50 | 133.20 | Turn limit |
| 35,840 | 0/50 | 138.50 | Turn limit |
| 112,640 | 0/50 | 139.90 | Turn limit |
| 249,856 | 0/50 | 139.88 | Turn limit |

At the final validation point, all 50 stochastic games ended at the turn limit,
none finished with city damage, and mean actions reached 139.88 of the maximum
140. None of these 50 games reached a zero-HP uncaptured city. The 95% Wilson
interval for capture probability from 0/50 observations is
0–7.13%; these are samples on one fixed map, not evidence about other layouts.
The fresh-process deterministic replay took 140 actions: 119 moves, 20
`EndTurn`s, one warrior melee attack, and no ranged attacks. The city healed
back to 100 HP. The final frame and verified engine replay are saved locally.

The selection rule puts deterministic capture first, then stochastic capture
rate, then earlier captures. Every checkpoint tied at zero captures, so the
selected checkpoint remains the initial step-0 network. The final `latest.zip`
is retained for diagnosis, but it did not demonstrate improvement over the
untrained baseline.

## Likely cause to review before spending more compute

There is a reward incentive to prolong a loss. Failure pays -1 only at the
terminal action, while PPO discounts each prior action by 0.99. For an
otherwise unchanged losing episode of N actions, its discounted task return
is `-0.99^(N-1)`: about -0.826 at 20 actions and -0.247 at 140 actions.
Thus spending more actions makes the delayed failure less costly to the
learner. Potential shaping telescopes to zero over a failed episode that
starts and ends at zero potential. The rising episode lengths and repeated
movement near the city are consistent with this incentive. This is an
inference from the reward equation and observed behavior, not a proof of the
network's internal reasoning.

A focused next experiment would make a failure equally costly in discounted
return regardless of its action count, while retaining the same engine,
scenario, observation, and legal-action mask. For example, terminal failure
could pay `-0.99^(1-N)` at action N, whose discounted contribution is always
-1. That changes the approved reward contract and should be reviewed before
training further. We have not changed it or started the three-seed experiment.

## Artifacts and reproduction

Generated, ignored artifacts are under `outputs/rl/r06-seed0-20261013/`:

- `experiment.json`: shared budget charges for both complete runs.
- `smoke-10000/` and `pilot-continue-to-250k/`: manifests, initial/latest/selected
  checkpoints, TensorBoard/CSV logs, training episodes, and every validation
  report with verified engine replay and reward sidecar.
- `pilot-validation.png`: validation capture rate and episode length across
  all checkpoints.
- `diagnostics-latest-deterministic/`: fresh-process verified failure replay,
  readable action log, and opening/final PNGs.

The exact commands were:

```sh
uv run --locked --group rl python -m rl.train --seed 0 --steps 10000 --eval-every 25000 --experiment-root outputs/rl/r06-seed0-20261013 --stage smoke --output outputs/rl/r06-seed0-20261013/smoke-10000
uv run --locked --group rl python -m rl.train --seed 0 --steps 239000 --eval-every 25000 --experiment-root outputs/rl/r06-seed0-20261013 --stage pilot --resume-from outputs/rl/r06-seed0-20261013/smoke-10000/checkpoints/latest.zip --output outputs/rl/r06-seed0-20261013/pilot-continue-to-250k
```

New executions require fresh output names; the saved artifacts preserve these
specific runs. Focused preparation tests: 6 passed; full RL-enabled suite: 211
passed; Ruff lint/format and staged diff checks passed.
