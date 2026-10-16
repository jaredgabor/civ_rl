# MM06 model-migration preflight and seed-0 pilot

Completed 2026-10-16. This is the required review boundary before MM07. No
seed-1/seed-2 confirmation runs were started, and the new final split remains
sealed.

## Outcome

The candidate interface and scorer passed the software milestone, but the
seed-0 learning hypothesis did not. At the matched 249,856-action boundary the
legacy MLP showed weak but measurable learning; the candidate scorer showed no
captures or city damage in any validation mode. More matched-seed training is
not recommended until this failure mode is investigated.

| Latest checkpoint, 249,856 actions | Legacy MLP | Candidate scorer |
| --- | ---: | ---: |
| Parameters | 40,692 | 40,866 |
| Training throughput | 591.7 actions/s | 345.6 actions/s |
| New terrain deterministic | 0/12 | 0/12 |
| New terrain stochastic | 3/24 | 0/24 |
| Open regression deterministic | 1/48 | 0/48 |
| Open regression stochastic | 5/48 | 0/48 |
| Canonical deterministic | 1/1 | 0/1 |
| Canonical stochastic | 16/25 | 0/25 |
| Invalid requests | 0 | 0 |

The legacy terrain wins were all on river-only layouts: 3/6 stochastic river
episodes, compared with 0/6 for hills, mountains, and mixed terrain. It had no
deterministic terrain wins. This is early learning evidence, not a satisfactory
terrain policy.

The scorer timed out with mean city HP 100 on all 24 stochastic terrain cases,
all 48 stochastic open cases, and all 25 stochastic canonical cases. During
its 239,616-action continuation it chose only 145 melee and 189 ranged attacks
across 1,726 completed episodes. It changed all 16 parameter tensors and had
finite losses, but learned a movement/end-turn policy that almost never
attacked. Its selected checkpoint therefore remains inherited step 0; the
latest checkpoint is reported above to show the attempted learning outcome.

## Frozen comparison bank

The generator was rerun with seed `20261015` and 12 layouts per split. The
suite digest is
`fd3962dae2a9f43fb9d68243ee07b721c6141a0c941c247436340fbc78456c75`.
Each split has one layout for every terrain-profile × distance-stratum pair.
All 36 scenarios have verified capture witnesses and none overlaps the 336
scenarios in the accepted Step 2 suite. The 12 validation layouts were used;
the 12 final layouts were not opened.

Reproduction:

```sh
uv run --locked --group rl python -m rl.terrain_suite \
  --placement-suite outputs/rl/step1-p01-placements-v1-proposal/suite.json \
  --output outputs/rl/mm06-comparison-suite-20261015 \
  --seed 20261015 --split-size 12
```

The existing open-regression and canonical validation banks were retained as
labeled regression diagnostics. They are not claimed as new held-out cases.

## Interface and artifact audits

- Reference controllers captured all 12 new validation layouts through both
  interfaces. Typed action-sequence hashes matched for every case.
- The canonical scripted trace captured on turn 3 in 12 actions through both
  interfaces with matching task and action-mix metrics.
- Random and seed-0 untrained baselines captured 0/24 stochastic terrain cases
  for each interface.
- Saved candidate sidecars covered candidate-list sizes 1–19 (mean 7.83) and
  independently rebuilt each ordered list, index, key, and typed action from
  standalone engine replays.
- Both smoke and continuation lineages had finite diagnostics and zero invalid
  requests. All 12 legacy and all 16 scorer parameter tensors changed from
  initialization; latest checkpoints contain 249,856 timesteps.
- Every completed training episode satisfied the discounted task/outcome
  identity and zero telescoped shaping return. Parent checkpoint hashes match
  the manifests. Both latest checkpoints reloaded in fresh processes and
  reproduced deterministic reports.

## Budget and runtime

The frozen cap is 2,002,944 actions and 10,800 seconds. MM06 used 499,712
actions and 1,926.25 seconds, including recorded baseline, smoke, pilot, and
fresh-process evaluation charges. Remaining capacity is 1,503,232 actions and
8,873.75 seconds; it is reserved unless a later review authorizes MM07 or a
different diagnostic experiment.

The scorer was about 42% slower in training throughput and also slower in
evaluation because candidate construction and audit data are produced per
decision. This remains inside the cap but matters for future comparisons.

## Recommendation at the review boundary

Do not launch the planned seed-1/seed-2 MM07 confirmation as currently frozen.
The seed-0 result provides no positive learning signal for the scorer, so two
more long runs would mostly measure repeatability of a known failure.

The next scoped diagnostic should isolate the scorer on the canonical and
open-placement tasks before returning to mixed terrain. In particular, inspect
candidate logits/action probabilities and the descriptor/reward credit path
for attack candidates versus movement and EndTurn. Keep the engine, reward,
and comparison final bank unchanged while diagnosing; any architecture,
curriculum, or reward change should create a new experiment lineage.

Artifacts are under
`outputs/rl/mm06-model-migration-20261015/`, including the ledger, frozen suite,
baselines, checkpoint lineages, validation curves, replay sidecars, and
fresh-process reload audits.
