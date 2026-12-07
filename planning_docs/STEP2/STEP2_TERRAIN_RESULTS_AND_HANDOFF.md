# Step 2 Terrain Results and Handoff

Date: 2026-10-14  
Experiment: `outputs/rl/step2-tr04-preflight-20261014`

## Outcome

Step 2 is implemented and the final banks were evaluated, but the learning
milestone is **not established**. Neither policy met the frozen 90% terrain and
open-map thresholds or the 80% per-profile/per-distance thresholds. Seed 1 was
clearly better than seed 0, so PPO learned something useful, but not a robust
terrain policy. Defender work should remain deferred.

| Policy | Terrain det./stoch. | Open det./stoch. | Canonical det./stoch. |
| --- | ---: | ---: | ---: |
| Untrained | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| Seed 0 | 2.1% / 8.1% | 8.3% / 18.8% | 100% / 98% |
| Seed 1 | 12.5% / 26.0% | 26.0% / 40.1% | 100% / 92% |

Both trained policies improved over their corresponding untrained baseline and
retained the canonical opening. Both made zero invalid policy requests.
Neither retained Step 1 open-map performance at the required 90% level.

## Terrain and distance results

Final terrain capture rates by profile:

| Seed | Hills det./stoch. | Mountains det./stoch. | Rivers det./stoch. | Mixed det./stoch. |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.0% / 8.3% | 0.0% / 3.3% | 8.3% / 17.5% | 0.0% / 3.3% |
| 1 | 25.0% / 30.8% | 0.0% / 16.7% | 12.5% / 36.7% | 12.5% / 20.0% |

Final terrain capture rates by starting-distance stratum:

| Seed | Distance 2 det./stoch. | Distance 3 det./stoch. | Distance 4+ det./stoch. |
| --- | ---: | ---: | ---: | ---: |
| 0 | 3.1% / 9.4% | 3.1% / 8.8% | 0.0% / 6.2% |
| 1 | 9.4% / 32.5% | 21.9% / 26.9% | 6.2% / 18.8% |

Rivers were the easiest profile for stochastic play; mountains were the
hardest deterministic profile. Longer approaches remained weak. Seed 1's
open-map rates also fell with distance (deterministic 46.9%, 18.8%, 12.5%), so
the main problem is broader navigation/coordination generalization, not only
terrain traversal.

## Training integrity and artifacts

- Ledger usage: 1,980,416 / 2,000,000 training actions and 5,025 / 10,800
  charged seconds. All ledger entries completed.
- Seed 1 trained from scratch for 990,208 actions; its selected checkpoint was
  step 702,464.
- Seed 0 has an execution caveat: the confirmation run resumed from the
  10,240-action smoke checkpoint, not the 249,856-action pilot checkpoint.
  Although its ledger charges total 990,208 seed-0 actions, its confirmation
  lineage contains only 750,592 cumulative actions. The final result is valid
  for the evaluated checkpoint, but it is not the planned 990,208-action
  continuation.
- Selected checkpoint SHA-256 values:
  - seed 0: `819fe03f2bcf50b03db500340097546e002459685a5178a6f5bfe83b3ad41cea`
  - seed 1: `c7e944028d00fd25d4e3476d4f85d284249df694315f0f968c4db9c403ee05f3`
- Final reports contain 576 terrain, 288 open-regression, and 101 canonical
  episodes per policy. The final banks are now consumed and must not be used
  for checkpoint selection or tuning.

Representative success/failure replays were independently verified and their
opening/terminal frames rendered under `tr06-renders/`:

- Seed 0: deterministic river success and mixed-terrain timeout.
- Seed 1: deterministic hills success and mountain timeout.

The failures show two distinct modes: units sometimes fail to approach the
city at all, while other episodes damage it but do not finish before turn 20.

## Recommendation

Do not add a defender yet. Design a new, separately banked experiment around a
staged curriculum: first recover strong open-map placement behavior, then add
single-mechanic terrain profiles, then mixed terrain. Preserve canonical and
open-map gates throughout. Consider a larger policy only after the curriculum
demonstrates that the current network is the limiting factor. Because the
final banks are consumed, any optimization must use new validation/final cases.

## Reproduction

The following pattern reproduces one final-bank report; substitute the seed,
bank, and output directory for the other five reports:

```sh
uv run --locked --group rl python -m rl.placement_evaluate \
  --model outputs/rl/step2-tr04-preflight-20261014/seed1-confirmation/checkpoints/selected.zip \
  --suite outputs/rl/step1-p01-placements-v1-proposal/suite.json \
  --terrain-suite outputs/rl/step2-tr01-terrain-v1-proposal/suite.json \
  --bank terrain_final --mode all --model-seed 1 \
  --output outputs/rl/step2-tr04-preflight-20261014/seed1-final-terrain
```

Verify and render a saved replay without loading either suite:

```sh
uv run --locked --group rl python -m replay.cli \
  --input outputs/rl/step2-tr04-preflight-20261014/seed1-final-terrain/det-hills-success.json \
  --frame 0:outputs/rl/step2-tr04-preflight-20261014/tr06-renders/recheck-opening.png \
  --frame 114:outputs/rl/step2-tr04-preflight-20261014/tr06-renders/recheck-terminal.png
```

