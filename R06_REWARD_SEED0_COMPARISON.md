# R06 seed-0 reward experiment: matched pilot comparison

Completed 2026-10-13 on the fixed `initial-siege` map. This report covers
Stages A and B of `RL_REWARD_EXPERIMENT_PLAN.md`: one new-reward run and one
matched legacy-reward control, each trained from scratch for 249,856 actions.
The review boundary is here. Training seeds 1–2 and the reserved 200-game final
bank have not been used.

## Main result

The new `turn-damage-v2` reward learned a reliable city capture in this seed-0
pilot. Its selected checkpoint captures on turn 2 in a fresh-process replay and
won **50/50** fixed validation games. The matched `legacy` reward, using the same
new 36-feature observation and identical starting network weights, also won
**50/50** at its selected checkpoint. Thus the experiment demonstrates learning
on the single-city benchmark, but does **not** establish that the new reward
was necessary or superior. Both arms learned with the added action-count
feature; the original 35-feature pilot won 0/50 at every checkpoint.

The initial weights in the two new arms were byte-for-byte equal as PyTorch
parameter tensors. Both used seed 0, the same four-environment PPO settings,
action mask, scenario, 50 sampling seeds, checkpoint schedule, and 10,240 plus
239,616 action segments. The only configured training difference was the reward
preset. The old 35-feature pilot is useful context, but its network input and
initial parameter shapes differ, so it is not a controlled reward comparison.

| Arm | Selected step | Selected validation captures | Selected mean turn / successful actions | Final-step validation captures | Final mean turn / successful actions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 35-feature pilot | 0 | 0/50 | unavailable | 0/50 | unavailable |
| Legacy reward, 36 features | 112,640 | 50/50 | 2.00 / 10.00 | 49/50 | 2.02 / 10.10 |
| Turn/damage v2, 36 features | 61,440 | 50/50 | 2.00 / 10.04 | 50/50 | 2.12 / 11.36 |

Both new arms first reached 50/50 at **35,840** actions. At 10,240 actions,
legacy was 15/50 and v2 was 7/50. At 35,840, the v2 captures averaged turn
2.74 and 14.24 actions; legacy averaged turn 2.36 and 11.70 actions. The v2
checkpoint-selection rule later chose step 61,440, where its successful games
averaged turn 2.00; the legacy selector chose step 112,640 for the same turn
average. The v2 selected checkpoint was reached earlier, but its advantage was
not consistent across checkpoints. This is one training seed, and the 50
validation games vary only the policy's action sampling on one fixed map.

Fresh-process evaluation of both **selected** checkpoints reproduced 50/50
stochastic captures. The 95% Wilson interval is 92.9%–100% for either selected
checkpoint. The final **latest** legacy checkpoint won 49/50, interval
89.5%–99.6%; v2 won 50/50. One failure in 50 samples does not establish a
meaningful gap. These intervals describe action-sampling variability on one
fixed map; checkpoint selection also used this same bank, so they are not
held-out estimates of training reliability. Returns from the two reward
formulas are not compared as a gameplay metric.

## What the agents did

The selected v2 policy uses 10 actions in its deterministic capture: four
moves, two slinger attacks, three warrior attacks, and one `EndTurn`. The city
heals from 55 to 65 HP between turns; on turn 2 the slinger and warriors reduce
it to zero, and a surviving warrior occupies the city. The selected legacy
policy also captures on turn 2 in 10 actions with the same action-type counts,
but a different move order and capturing warrior. Both replays were independently
loaded and verified against the engine in a fresh process. The final capture
frames and readable action logs are saved with those evaluations.

The last legacy checkpoint's lone stochastic failure was sampling seed 10006.
One warrior died, the other wandered away, and the slinger kept attacking; the
city reached zero HP transiently but ended turn 20 at 20 HP after healing. This
is a concrete failure mode, not evidence that the selected legacy policy fails
at the same rate. The v2 latest checkpoint had no failures in its 50 validation
games; that still gives only the Wilson interval above.

Across training (a changing policy, so not a stable success-rate estimate), v2
completed 20,648 games: 20,493 captures and 155 timeouts. Legacy completed
21,525: 21,342 captures and 183 timeouts. Both arms had zero invalid action
requests. Every recorded episode reward diagnostic and checked optimizer/value
diagnostic was finite. For all 20,648 v2 training games, discounted task return
matched its terminal score and discounted potential shaping summed to zero
within numerical tolerance. The selected replays are the representative
examples.

## Artifacts and budget

The ignored artifact root is `outputs/rl/r06-seed0-20261013/`:

- `reward-v2-smoke-10240/` and `reward-v2-pilot-249856/` contain manifests,
  initial/latest/selected checkpoints, optimizer and episode logs, validation
  reports, reward sidecars, and engine replays.
- `legacy-smoke-10240/` and `legacy-pilot-249856/` contain the matched control.
- `reward-v2-selected-verified/` and `legacy-selected-verified/` contain the
  fresh-process deterministic capture replays, logs, and PNG frames.
- `reward-v2-selected-validation/` and `legacy-selected-validation/` contain
  fresh-process 50-game selected-checkpoint validation reports.
- `reward-seed0-matched-comparison/` contains `comparison.json`,
  `comparison.md`, and `curves.png` for all 12 exactly matched checkpoint steps
  across the three arms.
- `experiment.json` records **750,592** total training actions including the
  original pilot and v2 preflight; **2,249,408** remain under the 3M cap.
  Total charged wall time is **1,358.56 s**, leaving **5,841.44 s** under the
  two-hour cap. The ledger has no active reservation.

The four training commands were:

```sh
uv run --locked --group rl python -m rl.train --seed 0 --steps 10000 --eval-every 25000 --reward-preset turn-damage-v2 --experiment-root outputs/rl/r06-seed0-20261013 --stage reward-v2-smoke --output outputs/rl/r06-seed0-20261013/reward-v2-smoke-10240
uv run --locked --group rl python -m rl.train --seed 0 --steps 239000 --eval-every 25000 --reward-preset turn-damage-v2 --experiment-root outputs/rl/r06-seed0-20261013 --stage reward-v2-pilot --resume-from outputs/rl/r06-seed0-20261013/reward-v2-smoke-10240/checkpoints/latest.zip --output outputs/rl/r06-seed0-20261013/reward-v2-pilot-249856
uv run --locked --group rl python -m rl.train --seed 0 --steps 10000 --eval-every 25000 --reward-preset legacy --experiment-root outputs/rl/r06-seed0-20261013 --stage legacy-smoke --output outputs/rl/r06-seed0-20261013/legacy-smoke-10240
uv run --locked --group rl python -m rl.train --seed 0 --steps 239000 --eval-every 25000 --reward-preset legacy --experiment-root outputs/rl/r06-seed0-20261013 --stage legacy-pilot --resume-from outputs/rl/r06-seed0-20261013/legacy-smoke-10240/checkpoints/latest.zip --output outputs/rl/r06-seed0-20261013/legacy-pilot-249856
```

Further work should follow the plan's Stage C decision: either run seeds 1
and 2 for both presets under equal budgets, or treat this as a successful
single-seed learning demonstration and move to a teaching walkthrough. The
200-game final bank should be used only after that choice and any further
configuration is frozen. The fixed-map benchmark does not test generalization
to other starts, terrain, cities, or active defenders.
