# Step 2 terrain-routing implementation plan

Proposed 2026-10-14. This plan supersedes the roadmap's recommendation to
optimize training scheduling before Step 2. The scheduling work remains a
possible later optimization; it is not a prerequisite for this milestone.

This document plans the addition of hills, mountains, and rivers to the varied
placement benchmark. It does not authorize implementation or training yet.

## 1. Objective and boundary

Train one policy per seed to capture the same passive, wall-less city across
unseen combinations of attacker placement and terrain on the existing 6×6
map. The policy must route around mountains, account for hills, and plan river
crossings while retaining its Step 1 open-map capability.

Keep this milestone narrow:

- Retain two attacking warriors, one attacking slinger, one passive city, the
  20-turn limit, sequential freely interleaved actions, and the existing combat
  and healing rules.
- Add only plains, hills, mountains, and river edges. Woods and ocean are not
  generated in this milestone.
- Hills and rivers affect movement only. Terrain combat bonuses remain
  excluded. Existing line-of-sight rules remain unchanged, but the range-1
  slinger makes them largely irrelevant here.
- Mountains are impassable.
- Entering a hill costs 2 movement points.
- A river crossing by these 2-movement units is legal only as the unit's first
  move from a full movement budget and consumes all remaining movement. This is
  the engine rule already approved and implemented.
- Keep the 115-action catalog, legal-action mask, `turn-damage-v2` reward,
  MaskablePPO algorithm, and current PPO hyperparameters unless the seed-0
  pilot provides evidence for a separately reviewed change.
- Use two independent training seeds, not three. Both must meet the milestone
  thresholds; a split 1/2 result is inconclusive rather than an automatic
  reason to add a third seed.
- Stop after the Step 2 results and handoff. Do not add defenders, new units,
  combat modifiers, walls, fog of war, or self-play.

## 2. What already exists

| Area | Existing behavior | Step 2 work |
| --- | --- | --- |
| Engine map | Validated terrain arrays and canonical undirected river edges | No rule change |
| Movement | Plains cost 1, hills cost 2, mountains/ocean are impassable, and the full-movement river exception is implemented | Regression tests over generated scenarios |
| Action mask | Derived from engine legality after every action | Verify hills, mountains, and rivers across the suite |
| Renderer/replay | Already renders terrain and rivers from self-contained snapshots | Use for suite review and failure diagnosis |
| Dynamic observation | 36 normalized unit, city, turn, and action-count values | Add explicit terrain and river features |
| Step 1 suite | Accepted train/validation/final placement splits | Reuse placements as the base layer without crossing split boundaries |
| Evaluation/training | Fixed case banks, per-layout reports, checkpoint selection, manifests, resume checks, and budget ledger | Generalize identities and reports from placement layouts to terrain layouts |

The simulation engine remains independent of Gymnasium, rendering, and
training libraries. Step 2 should not rewrite working movement rules merely to
make them convenient for the RL layer.

## 3. Terrain observation contract

The legal-action mask tells the policy what is legal now, but it does not show
why a future route will be blocked or expensive. The complete static map must
therefore be observed.

Use a flat 193-value observation for the new policy:

1. The existing 36 dynamic values, unchanged and in their existing order.
2. A 36-value row-major hill plane: 1 for hill, 0 otherwise.
3. A 36-value row-major mountain plane: 1 for mountain, 0 otherwise.
4. An 85-value river-edge plane over every undirected neighboring pair on the
   6×6 odd-row map, ordered by the lexicographically sorted canonical endpoint
   pair: 1 if that edge has a river, 0 otherwise.

Plains are represented by zero in both terrain planes. Separate binary planes
avoid suggesting a false ordinal relationship among terrain types. Encoding
each canonical river edge once avoids direction-dependent duplicates. All
values remain finite `float32` values in `[0, 1]`.

Define observation contract v3. Keep action v1 and reward v2. New v3 policies
receive zero-filled terrain/river planes on canonical and Step 1 open maps, so
one model can be evaluated across all accumulated scenario families.

Preserve explicit read-only support for historical v2 manifests and 36-input
checkpoints in their original open-map environments. They are not directly
loadable as v3 models, and Step 2 must not silently pad, reshape, or partially
load their neural-network weights. Historical reports remain valid. Training
the primary Step 2 policies starts from independent random initialization so
the two-seed result is not confounded by an undocumented weight transplant.

Tests must freeze the 85-edge ordering, exact offsets, normalization, immutability,
and observation differences for a moved river or terrain tile. Scenario-family
validation must reject woods, ocean, changed rules/rosters/deadlines, and maps
other than 6×6.

## 4. Terrain family and suite

Introduce a versioned `terrain-siege-v1` family. A terrain layout consists of:

- One accepted Step 1 base placement from the matching split.
- A complete 6×6 terrain grid.
- A canonical set of river edges.
- Derived profile and route-impact tags.
- Generator version/seed, split, stable layout ID, and content digest.

Starting unit and city tiles must remain plains. Rivers must join two passable
land tiles. The city must retain at least two passable adjacent attack tiles,
and no unit may begin trapped in a disconnected component. Full scenario
validation still owns the final legality check.

Generate four equally represented profiles:

| Profile | Proposed content | Required diagnostic effect |
| --- | --- | --- |
| `hills` | 4–8 hills; no mountains or rivers | A hill changes at least one attacker's minimum-turn approach cost |
| `mountains` | 2–5 mountains; no hills or rivers | A mountain blocks a direct approach and lengthens at least one passable route |
| `rivers` | One connected 3–6-edge river; no hills or mountains | A river changes at least one attacker's minimum-turn approach cost |
| `mixed` | 2–5 hills, 1–3 mountains, and one 2–5-edge river | Each included mechanic affects at least one audited approach or the verified witness |

The exact count is sampled deterministically within each range. Reject maps in
which the named mechanic is merely decorative. Route-impact checks should use
turn-aware movement costs, including movement reset and the fresh-turn river
rule, rather than treating all passable tiles as equal.

Proposed suite size:

| Split | Layouts | Per terrain profile | Per distance stratum within each profile |
| --- | ---: | ---: | ---: |
| Train | 192 | 48 | 16 |
| Validation | 48 | 12 | 4 |
| Final | 96 | 24 | 8 |

Select base placements only from the corresponding accepted Step 1 split.
Balance distance strata exactly and direction/city-location tags as closely as
the finite candidate pool permits. Report the actual counts rather than
claiming uniform coverage. Canonicalize warrior swaps and reject duplicate
full scenarios across all splits. A repeated terrain pattern on a different
placement is allowed, but the generator should report pattern reuse.

### Feasibility witness

Generalize the existing reference controller to use the actual map and
turn-aware movement state. Its bounded search must account for:

- Impassable destinations and unit occupancy.
- Hill entry costs.
- River crossings that require a fresh full movement budget.
- `EndTurn`, movement reset, positioning a slinger and surviving warrior, city
  healing, and melee-only capture.

Replay every witness through the public `Game` facade. Admit a layout only if
the engine reaches `city_captured` within the unchanged 20-turn/140-action
bounds. Save witness summaries and deterministic action-sequence digests for
review, not as observations or training data. Report rejected candidates by
reason so feasibility filtering cannot silently make the suite trivial.

The suite review should render at least two maps per profile and replay one
long or otherwise difficult witness per profile. Review the accepted suite and
digest before wiring it into substantial training.

## 5. Environment and training distribution

Version the environment specification so it can select canonical, Step 1 open,
or Step 2 terrain sources without ambiguous defaults. Keep independent layout
and engine RNG streams and validate reset options before mutating environment
state.

Use this frozen training mixture:

- 75% Step 2 terrain layouts from the terrain train split.
- 20% open layouts from the accepted Step 1 train split.
- 5% the original canonical opening.

Sample the four terrain profiles uniformly within the 75% terrain component,
then sample a layout uniformly within the chosen profile. This prevents the
generator's incidental profile counts from changing the training distribution
and gives 25% explicit rehearsal of earlier tasks.

Episode metadata and vectorized terminal information must include the scenario
family, terrain layout ID, base placement ID, split, profile, distance stratum,
terrain counts, river-edge count, suite digests, and engine seed. Resume must
require exact matches for both accepted suite digests, observation contract,
mixture, PPO/reward settings, and validation case digests.

The reward stays unchanged for the first experiment. Longer terrain routes are
legitimately less efficient and may earn smaller turn/action bonuses. The
existing damage potential provides no navigation shaping, so a stalled pilot
is possible. Diagnose paths and action sequences first; do not silently add a
distance-to-city reward that could favor geometrically close but blocked
positions. A single-mechanic-to-mixed curriculum is the preferred controlled
fallback, but requires review after the pilot.

## 6. Evaluation and checkpoint selection

Keep training seed, terrain layout, engine seed, and stochastic action-sampling
seed distinct. Deterministic evaluation runs once per layout; stochastic
evaluation uses fixed samples and layout-cluster uncertainty intervals.

### Validation banks

- Terrain: all 48 validation layouts, one deterministic plus two stochastic
  episodes per layout (144 episodes).
- Open placement regression: a stable, tag-balanced 48-layout subset of the
  accepted Step 1 validation split, one deterministic plus one stochastic
  episode per layout (96 episodes).
- Canonical regression: one deterministic plus 25 stochastic episodes.

Rank checkpoints lexicographically:

1. Canonical deterministic capture and at least 90% canonical stochastic
   captures.
2. At least 85% deterministic and stochastic open-placement regression
   captures.
3. Deterministic terrain capture rate.
4. Mean stochastic terrain capture rate with equal layout weight.
5. Lower successful capture turns, then action count.
6. Earlier checkpoint on an exact tie.

The 85% validation gate protects accumulated capability without letting a
small regression dominate all terrain learning. Final milestone retention is
still evaluated against the stricter 90% threshold below.

### Final banks

Open final cases only after both seeds' selected checkpoint identities and
SHA-256 hashes are frozen:

- Terrain: all 96 final layouts, one deterministic plus five stochastic
  episodes per layout (576 episodes per policy).
- Open placement regression: a stable, tag-balanced 96-layout subset of the
  accepted Step 1 final split, one deterministic plus two stochastic episodes
  per layout (288 episodes per policy).
- Canonical regression: one deterministic plus 100 stochastic episodes.

The Step 1 final layouts are already known from the prior milestone, so their
reuse measures retention rather than new Step 2 generalization. Only the new
terrain final combinations support the Step 2 held-out claim. They must not be
used for checkpoint selection or post-final tuning.

Report each seed separately and include:

- Aggregate deterministic/stochastic capture, clustered intervals, turns, and
  actions.
- Results by terrain profile, distance, direction, city location, terrain-count
  bands, and whether the witness crossed a river or entered a hill.
- Deaths, timeout damage, zero-HP uncaptured cases, invalid requests, and action
  mix.
- Original canonical and Step 1 open-map retention.
- Reference-controller and corresponding untrained-network baselines.
- Deterministically selected success/failure replays for every terrain profile
  and both policy modes when available.

## 7. Streamlined experiment protocol

Use a separate Step 2 ledger capped at 2,000,000 training actions and 10,800
charged seconds. The time cap is deliberately generous because the scheduling
optimization is deferred; it is a safety ceiling, not a target.

1. Run suite/controller baselines, untrained baselines, and a roughly
   10,000-action seed-0 smoke. Verify finite updates, exact reward identities,
   zero invalid requests, metadata, and fresh-process reload.
2. Continue seed 0 to roughly 250,000 cumulative actions, evaluating at
   initialization and approximately every 50,000 actions. Review the pilot.
3. If learning is progressing and regression gates are credible, freeze all
   settings. Continue seed 0 and train seed 1 independently from scratch to at
   most 990,208 cumulative actions each, including seed 0's earlier segments.
4. Freeze one selected checkpoint per seed using validation only, hash them,
   then open the final banks once.
5. Stop and report honestly. Final results cannot trigger checkpoint reselection
   or more training under the same final cases.

Both training seeds must satisfy all of these point-estimate thresholds:

- At least 90% deterministic terrain capture across final layouts.
- At least 90% mean stochastic terrain capture across final layouts.
- At least 80% capture for every terrain profile and distance stratum in both
  modes.
- At least 90% deterministic and stochastic capture on the locked Step 1 open
  regression subset.
- Canonical deterministic capture and at least 90% stochastic canonical
  capture.
- Clear improvement over the corresponding untrained initialization, finite
  diagnostics, zero invalid policy requests, and verified fresh-process replay.

With only two training seeds, report uncertainty and avoid claiming broad PPO
reliability. A 1/2 pass means the milestone is not established. Do not add a
third seed, weaken thresholds, alter final layouts, or exceed the cap without a
new user decision.

## 8. Ordered implementation tickets

| Ticket | Work | Acceptance criteria and boundary |
| --- | --- | --- |
| TR01 — Terrain family and suite | Add terrain layout identity, deterministic generator, route-impact audit, turn-aware controller, split/digest validation, and rendered suite review | Proposed 192/48/96 suite is legal, unique, balanced as specified, mechanically relevant, and engine-winnable; all witnesses replay; exclusions and coverage documented. **Review suite before continuing.** |
| TR02 — Observation and environment | Add versioned 193-value observation, frozen river-edge catalog, terrain environment modes/mixture, reset metadata, and historical v2 compatibility | Exact planes/ordering tested; deterministic independent reset streams; no held-out training access; canonical and open v3 encodings use zero map planes; invalid options/actions leave state unchanged |
| TR03 — Evaluation and training integration | Generalize cases, reports, checkpoint ranking, manifests, logging, reload/resume, and CLIs for terrain plus both regression families | Per-layout modes and clustered summaries are correct; retention gates dominate ranking; auto-reset identities survive; mismatched suites/contracts are rejected; standalone replays need no suite file |
| TR04 — Preflight and freeze | Run reference, untrained, mask/reward/coverage audits, bounded PPO smoke, reload, render, and measured cost review | Reference wins every admitted layout; smoke updates finite parameters with zero invalid requests; observation/action/reward audits pass; proposed cap remains credible. **Review before substantial training.** |
| TR05 — Two-seed learning experiment | Run staged seed-0 pilot, review it, then finish seeds 0 and 1 under frozen settings and open final banks only after checkpoint freeze | Actual budgets, every validation step, selected/latest checkpoints, failures, final results, hashes, and replay verification recorded; no tuning on final cases. **Review seed-0 pilot before confirmation.** |
| TR06 — Results and handoff | Write the final terrain report, reproducible commands, representative rendered success/failure walkthroughs, limitations, and next recommendation | One-policy performance across terrain explained per seed; Step 1/canonical retention documented; progress log updated. **Stop before adding a defender.** |

For every implementation ticket, run focused tests followed by:

```sh
uv run --locked --group rl pytest
uv run --locked --group rl ruff check .
uv run --locked --group rl ruff format --check .
git diff --check
```

Keep bulk suites, checkpoints, reports, replays, and frames under ignored
`outputs/`. Commit source, tests, accepted small manifests if appropriate, and
review documents. Update `planning_docs/IMPLEMENTATION_PROGRESS.md` after every ticket.

## 9. Review decisions

The proposed defaults are:

1. Terrain changes movement only; no woods, ocean, or terrain combat bonuses.
2. A 193-value flat observation with two tile planes and one canonical river
   edge plane.
3. A balanced 192/48/96 suite across hills, mountains, rivers, and mixed maps.
4. A 75% terrain / 20% Step 1 open / 5% canonical training mixture.
5. Fresh training rather than modifying Step 1 checkpoint input layers.
6. Two seeds, a 2,000,000-action / three-hour cap, and a required 2/2 pass.
7. The success and retention thresholds in section 7.

Approve or revise these before TR01 implementation. The first mandatory review
boundary is the generated suite; the second is the seed-0 pilot. These gates
keep the experiment streamlined without hiding a bad task distribution or
spending the full two-seed budget on a policy that is not learning.
