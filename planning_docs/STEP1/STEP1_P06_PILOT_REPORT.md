# Step 1 P06 seed-0 pilot review

Status: the planned seed-0 pilot is complete at 249,856 cumulative actions.
This is the explicit P06 pilot review boundary: no independent-seed
confirmation has started, and the reserved final placement and canonical banks
remain sealed.

The pilot continued the P05 seed-0 smoke checkpoint rather than restarting.
It used the accepted placement suite, 10% canonical / 90% uniform training
mixture, `turn-damage-v2`, unchanged 36-feature observation and 115-action
catalog, unchanged MaskablePPO settings, and the frozen validation case banks.

## Result

The policy learned transferable siege behavior and improved at every placement
validation checkpoint. Its final/latest checkpoint is also the selected
checkpoint.

| Cumulative actions | Placement deterministic | Placement stochastic | Canonical deterministic | Canonical stochastic |
| ---: | ---: | ---: | ---: | ---: |
| 10,240 | 1/96 | 13/192 | 0/1 | 12/50 |
| 60,416 | 3/96 | 49/192 | 0/1 | 47/50 |
| 110,592 | 9/96 | 59/192 | 1/1 | 46/50 |
| 160,768 | 11/96 | 80/192 | 1/1 | 47/50 |
| 210,944 | 23/96 | 104/192 | 1/1 | 48/50 |
| 249,856 | 26/96 | 118/192 | 1/1 | 45/50 |

The final checkpoint passes the canonical retention gate exactly: deterministic
capture and 90% stochastic capture. Placement capture is 27.1% deterministic
and 61.5% stochastic. The layout-cluster bootstrap interval for stochastic
capture is 54.2%–68.2%. These results are well above the untrained network's
0/96 and 0/192, but still far below the final 90% milestone. No final-bank
claim can be made from validation results.

The deterministic/stochastic placement rates by minimum starting distance are:

| Distance | Deterministic | Stochastic |
| --- | ---: | ---: |
| 2 | 17/32 (53.1%) | 46/64 (71.9%) |
| 3 | 8/32 (25.0%) | 39/64 (60.9%) |
| 4+ | 1/32 (3.1%) | 33/64 (51.6%) |

Distance 4+ deterministic play is the dominant weakness. Across all placement
validation cases, 52 deterministic and 85 stochastic episodes reached zero
city HP without ultimately capturing; this remains a coordination/capture
failure rather than an inability to damage the city. Among successful cases,
mean capture was turn 9.7 / 35.7 actions deterministic and turn 10.8 / 47.3
actions stochastic. Timeout city HP averaged 53.4 and 57.8 respectively.

## Integrity and runtime audit

The continuation performed 2,340 optimizer updates over 239,616 new actions,
for 249,856 cumulative actions including the smoke. It completed 2,820
episodes: 2,508 train-suite and 312 canonical, spanning all 384 training
layouts plus canonical. Validation and final layouts never entered training.
There were 1,348 training captures and 1,472 timeouts.

There were zero invalid policy requests. All parameters and optimizer
diagnostics were finite. Across every continuation episode, the largest task
return identity error was `2.3e-16`, the largest shaping-telescope error was
`7.3e-16`, and episode length never exceeded the 140-action bound. The selected
and latest checkpoints have identical finite parameters at action 249,856.
Fresh-process deterministic evaluation reproduced 26/96 placement and 1/1
canonical captures. Independent longest-distance success and failure replays
verified without loading the suite file.

The continuation took 580.7 seconds: 330.1 seconds training and 250.3 seconds
validation. The approved ledger now charges 249,856 actions and 878.1 seconds,
leaving 2,750,144 actions and 9,921.9 seconds.

During review, an additive report defect was found: tag summaries pooled
deterministic and stochastic cases even though raw episodes preserved the
mode. Report schema v4 adds explicit per-mode tag summaries; it does not change
cases, selection, training, rewards, or the results above. Existing v3 reports
remain readable.

## Recommendation at the pilot gate

Continue the frozen experiment. The validation curve is still improving,
canonical retention meets the agreed gate, diagnostics are healthy, and the
remaining approved budget fits this schedule:

- Continue seed 0 by 740,352 actions to 990,208 cumulative.
- Train seeds 1 and 2 from scratch for 990,208 actions each.
- Keep validation approximately every 50,000 actions and retain the current
  selection rule.
- Freeze all three selected checkpoints before opening the final banks.

Those runs require 2,720,768 further actions and leave 29,376 actions of the
3,000,000 cap. Do not change the reward, sampling mixture, suite, architecture,
or case banks in response to this pilot. The final banks must remain sealed
until all three selected checkpoints are frozen.
