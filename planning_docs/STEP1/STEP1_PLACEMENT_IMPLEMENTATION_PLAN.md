# Step 1 implementation plan: varied siege starting positions

Proposed 2026-10-13. Implements Step 1 of
[NEXT_STEPS_ROADMAP.md](../ROADMAP/NEXT_STEPS_ROADMAP.md). This document is a planning
artifact; no implementation or training is started by creating it.

## 1. Objective and boundary

Train one policy to capture a passive city across varied city locations and
attacker formations on the existing open 6×6 map. Evaluate on placements that
were excluded from training, while retaining success on the original opening.

Keep the two warriors, one slinger, passive wall-less city, standard rules,
full visibility, 20-turn deadline, and deterministic combat. Change only initial
positions. Terrain, army sizes, active defenders, additional cities, and new
combat rules belong to later roadmap steps.

The R06 confirmation is complete: all three seeds of both reward variants won
200/200 final-bank games and captured deterministically. Review that report and
complete the R07 handoff before starting this implementation unless the user
explicitly changes that order. Step 1 ends
with its own results review; do not proceed automatically to terrain variation.

## 2. Findings from the current implementation

| Component | Current behavior | Step 1 change |
| --- | --- | --- |
| `engine/scenarios.py` | `ScenarioSpec` already accepts arbitrary valid placements; `InitialSiegeScenario` fixes one opening | Build ordinary scenario specs for new layouts; retain the original scenario unchanged |
| `rl/observation.py` | 36 values include all three unit positions, city position, HP/action state, turn, and accepted action count; validation compares the entire canonical opening | Separate scenario validation from encoding; add strict placement-family validation |
| `rl/actions.py` | 115 actions cover all 36 destinations for each unit, attacks on city 0, and `EndTurn` | Reuse the catalog and engine-derived masks unchanged |
| `rl/env.py` | Constructs one game and resets that same scenario; rejects reset options | Support an explicit fixed-layout mode and a seeded training-layout sampler |
| `rl/evaluate.py` | Evaluates one opening using policy-sampling seed banks; deterministic mode requires one episode | Evaluate explicit layout/engine-seed/sampling-seed cases and rank checkpoints across layouts |
| `rl/train.py` | Creates canonical environments and records a single scenario; resume checks config and sampling bank | Configure layout pools per environment; persist suite identity, sampling policy, and evaluation cases |
| `rl/baselines.py` | Original scripted trace only solves its original opening; loader checks exact contracts | Preserve that baseline's scope; support explicit compatibility checks for historical 36-feature models |

**No new observation features are necessary for this step.** The board and
rules remain fixed, and positions are already observed. Keep the 36 values,
feature order, normalization, MLP architecture, and action IDs. Relative
coordinates or a new spatial architecture would be separate experiments if
learning stalls, rather than simultaneous changes to this baseline.

The reward also remains `turn-damage-v2` with its existing coefficients. The
140-action bound still holds: three units have six total movement points per
turn, each unit action consumes at least one, and there is one `EndTurn`.
All initial cities have full HP, so the existing zero initial potential and
discounted reward identities continue to apply.

## 3. Placement family and frozen layout suite

Introduce a versioned `open-siege-placements-v1` family. Its validator requires:

- Exactly the existing 6×6 plains map, no features or rivers, standard rules,
  and turn limit 20.
- Unit IDs/types/owners in the original order: attacking warrior 0, warrior 1,
  slinger 2; defending city 0. Fresh HP, movement, and flags come from normal
  engine construction.
- Four distinct in-bounds positions, with engine state validation succeeding.
- No other rule, roster, or map variation, even when array shapes still match.

Keep the canonical-only validator available for historical evaluation. Family
membership and experiment-suite membership are separate: a structurally valid
layout is not automatically allowed in a training or evaluation split.

### Proposed suite construction

Generate a finite, reproducible suite before model training. Use the engine's
hex-distance helpers rather than row/column distance or ad hoc rotation math.

- Allow cities in the interior, along edges, and at corners.
- Start with compact attacker formations: maximum pairwise hex distance 2.
- Require minimum attacker-to-city distance at least 2, avoiding openings with
  an immediate attack. Define distance strata by that minimum: 2, 3, and 4+.
- Cover different directions and include formations whose units all start on
  one boundary row or column. Tag these as edge starts; record all matching
  edges for corner cases. Do not restrict the suite to one edge.
- Proposed sizes: 384 training, 96 validation, and 192 final layouts, balanced
  across the three distance strata. Audit direction, city-location, and
  edge-start coverage before accepting the suite.
- Record direction using the city-to-attacker-centroid angle in the existing
  hex-center geometry, binned into six 60-degree sectors with a documented
  fixed origin and boundary convention.

Persist a stable layout ID, full placements, tags, generator version/seed,
split, and content digest. Detect split overlap by actual placements, not seed
or scenario name. Group layouts that differ only by swapping the two identical
warriors into the same split. Exclude the canonical opening and its warrior
swap from all held-out pools. Distinct positions may recur across splits; the
claim is unseen joint layouts within this family, not unseen coordinates or
map sizes. Report geometric similarities as a limitation.

Construction must be bounded and fail clearly if coverage/size constraints
cannot be met. Do not silently relax them or loop indefinitely. Review the
coverage audit at P01 before freezing the suite.

### Feasibility gate

Reachability alone does not prove a siege is winnable. Before training, obtain
a verified winning action sequence for every admitted layout using a bounded,
deterministic reference controller or search. A simple controller can route
units, use the slinger to damage the city, and preserve a warrior for capture;
its actual success must be checked through `Game`, not assumed.

Record candidate counts, rejected/unsolved layouts, controller version, and
witness capture turns. A controller failure means feasibility is unverified,
not that the layout is impossible. If this gate cannot produce the proposed
suite, stop at P01 for a revised construction proposal. Do not build a general
optimal planner or quietly remove layouts after observing learned-policy
failures. This suite is explicitly conditioned on reference-controller success.
Witness actions are verification artifacts, never observations or training data.

## 4. Environment, randomness, and compatibility

Add a serializable environment specification separate from PPO hyperparameters:
mode (`canonical`, explicit fixed layout, or training pool), family version,
suite digest, allowed split, and sampling-mixture settings. An environment may
use one source at a time; reject ambiguous constructor arguments.

For training resets, sample 10% canonical episodes and 90% uniformly from the
balanced training pool. All workers share the same immutable suite but have
independent local RNGs and games. Keep this distribution fixed for the first
experiment; no automatic difficulty schedule.

`reset(seed=k)` must reproduce the layout selection and initial state.
Subsequent `reset()` calls advance the local stream. Derive layout and engine
randomness from documented independent child streams so changes in engine RNG
consumption do not alter the layout sequence. Do not use process-global NumPy
or Torch RNGs for layout sampling.

Evaluation supplies a fixed case/layout explicitly, without sampling from the
training pool. Validate reset options before changing the current game or RNG
state. Build and install a fresh `Game` for a newly selected scenario; reset
action counts, event history, renderer overlays, and episode metadata. Add
layout ID, suite digest, split, distance stratum, and engine seed to `info`.
Preserve terminal observations and layout identity correctly through vectorized
auto-reset so episode logs describe the episode that just ended.

Keep observation v2, action v1, and reward v2 because their meanings do not
change. Add an environment-spec/suite contract and version the changed manifest,
evaluation report, and sidecar schemas. Avoid changing the PPO config schema
merely to store environment settings.

Historical manifests without an environment spec map explicitly to canonical
mode. Test loading the existing 36-feature checkpoints for read-only transfer
evaluation; continue rejecting incompatible 35-feature models. Training starts
from scratch for the primary experiment. Warm starts, if later requested, must
be labeled transfer experiments and must not masquerade as continuation.

Resume requires matching environment spec, suite digest, split/mixture,
hyperparameters, contracts, and validation cases. Preserve the existing
non-bitwise continuation disclaimer. Saved engine replays already include full
scenario data: retain engine replay/ruleset versions unless their schemas or
mechanics actually change, and test replay without access to the suite file.

## 5. Evaluation and checkpoint selection

Separate three sources of variation: training seed, layout, and action-sampling
seed. Represent evaluation as explicit cases with all relevant identities.

| Evaluation | Proposed cases | Use |
| --- | --- | --- |
| Placement validation | 96 layouts; one deterministic and two fixed stochastic samples per layout | Checkpoint selection |
| Canonical validation | One deterministic and 50 stochastic episodes | Regression gate |
| Placement final | 192 held-out layouts; one deterministic and five reserved stochastic samples per layout | Final performance after checkpoints/settings are frozen |
| Canonical final | One deterministic and 200 reserved stochastic episodes | Final retention of original capability |

Use new named Step 1 case banks. Do not repurpose the original R06 final bank
for tuning. Sampling seeds are fixed in the case manifest and distinct between
validation and final banks. Evaluation owns its environments and restores caller
RNG state; it must not advance training layout streams.

Retain the old single-opening evaluation mode. Deterministic placement evaluation
runs once per distinct layout, rather than once overall or repeatedly on an
identical opening. The original fixed action script remains canonical-only.

Proposed checkpoint ranking, lexicographically:

1. Meets canonical retention gate: deterministic win and at least 90%
   stochastic canonical validation captures.
2. Deterministic capture fraction across placement validation layouts.
3. Mean stochastic capture fraction across layouts, with equal layout weight.
4. Lower mean successful capture turns, then successful action count.
5. Keep the earlier checkpoint on an exact tie.

Report gate failures even if a checkpoint ranks highest. Do not select on reward
return or reference-controller agreement. Compare against uniform random legal
actions, each run's untrained network, the reference controller, and the frozen
existing 36-feature checkpoint as a zero-shot transfer diagnostic.

Report every training seed separately. Include capture rates by distance,
direction, edge-start tag, and city interior/edge/corner; capture turns/actions
conditional on success; deaths, timeout damage, and zero-HP uncaptured failures.
For stochastic placement results, estimate uncertainty by resampling layouts
with all their episodes together, not treating repeated samples of one layout
as independent maps. Report sample counts and avoid pooling training seeds as
independent episode observations. Canonical sampling intervals can retain the
existing Wilson calculation.

Retain the first success and failure replay per distance stratum and evaluation
mode when available, with exact case IDs and full replay-linked sidecars.
Representative selection must be deterministic, not hand-picked.

## 6. Ordered implementation tickets

| Ticket | Work | Acceptance criteria and boundary |
| --- | --- | --- |
| P01 — Family and suite | Add strict placement-family validation, bounded generator, layout identities/splits, coverage audit, and feasibility controller/witness verification | Reproducible suite; no split overlap including warrior swaps; engine-valid layouts; all admitted layouts have verified wins; coverage and exclusions reported. **Review suite and feasibility before proceeding.** |
| P02 — Environment and contracts | Add environment spec, seeded reset sampling, explicit fixed cases, episode metadata, and compatibility handling; refactor observation validation | Same 36 features and 115 IDs; deterministic reset sequences; independent workers; no held-out training layouts; unsupported rules/maps rejected; canonical behavior unchanged; invalid options/actions do not mutate state |
| P03 — Placement evaluation | Extend cases, reports, selection, baselines, replay sidecars, and comparison tooling | Correct per-layout deterministic evaluation and stochastic aggregation; canonical gate/ties tested; RNG isolation; full metadata and standalone replay verification; historical reports remain clearly labeled and readable |
| P04 — Training integration | Wire environment specs into vector environments, logs, manifests, checkpoint loading/resume, CLI, and budget accounting | Auto-reset logs retain ending layout; mismatched suite/selection config rejected on resume; old 36-feature checkpoint transfer evaluation works; bounded smoke updates finite parameters with zero illegal requests |
| P05 — Preflight and experiment freeze | Run baseline suite evaluations and a fresh-process smoke reload; audit coverage, masks, rewards, and costs; write preflight report | Full validation passes; measured evaluation cost fits the proposed budget or a revised budget is presented. **Review before substantial training.** |
| P06 — Learning experiment | Run the staged pilot and independent seeds using frozen settings and validation-only selection | All seeds, actual budgets, failures, and selected/latest results recorded; final banks used after freeze; milestone assessed honestly. **Review pilot before confirmation.** |
| P07 — Results and handoff | Write placement results report, reproducible commands, representative replays/frames, limitations, and next recommendation | One-policy performance across layouts explained; original benchmark retention documented; progress log updated. **Stop before Step 2.** |

Likely new modules: `rl/scenarios.py` for family/environment specifications and
suite access, plus a dedicated suite construction/verification module. Keep
generation and evaluation orchestration outside the engine; use `ScenarioSpec`
and `Game` as consumers already do. Final filenames may follow repository
conventions without changing ownership boundaries.

After every code ticket, run focused tests and:

```sh
uv run --locked --group rl pytest
uv run --locked --group rl ruff check .
uv run --locked --group rl ruff format --check .
git diff --check
```

Test meaningful behavior: codec/mask equivalence over varied states; exact
canonical regression; bounded reward identities at varied starts; reset and
invalid-action isolation; split leakage; terminal auto-reset metadata; corrupt
suite rejection; reload/resume checks; and fresh-process replay reconstruction.
Keep long training outside pytest. Update `planning_docs/IMPLEMENTATION_PROGRESS.md` after
each ticket. Track suite definitions/manifests needed for reproduction; keep
bulk runs, witness replays, and rendered outputs under ignored `outputs/`.

## 7. Proposed experiment and success criteria

Use the current MaskablePPO recipe and `turn-damage-v2` reward unchanged. This
step tests placement generalization, not another reward comparison.

Proposed separate Step 1 experiment cap: 3,000,000 training actions and two
hours of charged experiment wall time, including baselines, validation,
standalone evaluations, smoke runs, pilots, and restarts. Do not reuse or reset
the R06 ledger. Measure suite construction separately in the preflight report.
If evaluation cost makes this budget impractical, revise it at P05 before the
experiment; do not quietly reduce final coverage or exceed the cap.

1. Run a roughly 10,000-action seed-0 smoke, then continue to roughly 250,000
   cumulative actions, accounting for complete rollout rounding.
2. Validate at initialization, approximately every 50,000 actions, and segment
   ends. Inspect both selected and latest checkpoints and review the pilot.
3. If promising, freeze settings and run training seeds 0, 1, and 2 for the same
   cumulative budget, up to 1,000,000 actions each including prior segments.
   Round allocations to fit the shared cap; reserve smoke/restart charges.
4. Freeze selected checkpoints before final evaluation. Final outcomes do not
   guide further tuning; any follow-up requires a new held-out test design.

Proposed milestone: at least two of three training seeds satisfy all of:

- At least 90% deterministic capture across final placement layouts.
- At least 90% mean stochastic capture across final placement layouts.
- At least 80% for each distance stratum in both modes.
- Canonical deterministic capture and at least 90% stochastic canonical capture.
- Improvement over the corresponding untrained network, finite diagnostics,
  zero invalid policy requests, and verified fresh-process successful replays.

These are point-estimate thresholds; report uncertainty rather than claiming
their confidence bounds necessarily exceed the thresholds. Report all training
seeds, including failures. If the existing frozen policy already meets the
placement thresholds, explicitly distinguish transferred capability from gains
caused by the new training.

If learning stalls, inspect failures by stratum and action sequence first.
Propose one controlled change at the pilot boundary. Do not silently weaken
the city, change rewards/deadlines, filter failed layouts, or add new mechanics.
Success establishes generalization within this verified compact-formation,
open-map placement family, not arbitrary armies, terrain, or full warfare.

## 8. Related documents

- [Roadmap](../ROADMAP/NEXT_STEPS_ROADMAP.md)
- [Current RL plan](../RL/RL_IMPLEMENTATION_PLAN.md)
- [Reward contract and experiment plan](../REWARD/RL_REWARD_EXPERIMENT_PLAN.md)
- [Completed three-seed confirmation](../REWARD/R06_REWARD_STAGE_C_REPORT.md)
- [Progress log](../IMPLEMENTATION_PROGRESS.md)
