# Turn-aware capture and deadline-damage reward experiment

Status: RE01–RE03 and Stages A–C complete. See
`R06_REWARD_SEED0_COMPARISON.md` and `R06_REWARD_STAGE_C_REPORT.md` for measured
results. R07 awaits review.
This document specifies the next R06 experiment. A budgeted 1,024-action v2
preflight completed, but it is too short to assess learning.
It supplements `RL_IMPLEMENTATION_PLAN.md`; the completed v1 pilot remains
documented in `R06_PILOT_REPORT.md`.

## 1. Objective and scope

Test whether an explicit preference for earlier capture and partial credit for
deadline damage improves learning on the existing initial-siege scenario.
Remove the current incentive to spend extra actions postponing a loss.

Preserve the engine, city healing, passive wall-less defender, 20-turn deadline,
melee-only capture, freely interleaved unit actions, 115-action catalog, masks,
PPO settings, and potential weight. The experiment changes the reward and adds
one observed counter needed to make that reward depend only on observed state
and the next transition. The turn-3 scripted victory remains a reference, not
a demonstration supplied to the learner or proof of optimality.

## 2. Exact proposed reward contract

For the completed legal transition, define:

- `t`: engine turn on capture, numbered 1 through 20.
- `n`: accepted engine actions since reset, including this transition and
  every `EndTurn`, bounded by 140.
- `d`: `1 - city_hp / city_max_hp`, using the resulting snapshot.
- `gamma`: 0.99, shared by PPO and potential shaping.

Define an outcome score `S` at termination:

```text
capture:             S = 1 + 0.03 * (20 - t) + 0.01 * (140 - n) / 139
turn limit:          S = -1 + 0.25 * d
attackers destroyed: S = -1

task_reward = 0                         for an ongoing episode
task_reward = S / gamma**(n - 1)        for a terminal transition

Phi(s) = 0.5 * (1 - city_hp / city_max_hp)   if nonterminal
Phi(s) = 0                                  if terminal

shaping_reward = gamma * Phi(next_state) - Phi(current_state)
reward = task_reward + shaping_reward
```

Use final HP after the entire engine action, including healing on the final
`EndTurn`. Do not use lowest-ever HP or accumulated damage. A city reduced to
zero HP by a ranged attack remains uncaptured and can heal; it earns no capture
score. All-dead outcomes receive no damage credit. The initial roster's slinger
cannot be killed by this passive defender, so all-dead coverage requires an
internal test fixture, as it does today.

With `n` total transitions, the discounted task return from reset is exactly
`gamma**(n-1) * task_reward = S`. Shaping sums to
`-Phi(initial) + gamma**n * Phi(terminal) = 0` for this initially undamaged city.
Therefore the complete discounted episode return is also `S`.

| Property | Expected result |
| --- | --- |
| Undamaged timeout after 20 or 140 actions | Discounted return -1 in either case |
| Timeout at 20% remaining HP | Discounted return -0.8 |
| Capture on turn 20 | Score at least +1 |
| Capture on turn 5 after 30 actions | Score approximately +1.45791 |
| Same capture turn, one fewer action | Score increases by 0.01/139 |
| One turn earlier | +0.03, exceeding the entire possible +0.01 action bonus |

The win score lies within [1, 1.58]; timeout scores lie within [-1, -0.75].
These are conservative bounds, not claims that every endpoint is reachable.
At gamma 0.99 and at most 140 actions, terminal compensation is at most about
4.043. Absolute task rewards are bounded by about 6.39; shaping may add or
subtract from the per-transition total. Raw terminal rewards can be larger for
longer episodes even though their discounted contribution is unchanged.

These priorities apply to individual outcomes. Maximizing expected score can
still trade capture probability against faster wins or better failed outcomes;
it does not guarantee lexicographic maximization of capture probability.
Evaluation and checkpoint selection must continue to prioritize actual capture.

The correction removes a reward advantage for wasting actions; it does not
penalize every wasted action in failed games. Partial credit could also produce
a policy that damages the city near the deadline but never captures it. Both
are behaviors to inspect, rather than reasons to silently alter coefficients.

## 3. Observation, configuration, and compatibility

Append `accepted_action_count / 140` at index 35. Preserve indices 0–34,
including turn/20 at index 34. The observation becomes 36 float32 values in
[0, 1], with a fresh array returned each time.

At reset the count is zero. After action n it is n/140. Derive it from the
wrapper's accepted engine history and pass it explicitly to the encoder and
reward calculation; do not add RL metadata to engine snapshots. Reject invalid
count types or values. The existing invalid-action fallback must preserve the
count, board, history, and observation, and masked training must still stop if
it encounters an invalid request. Vectorized auto-reset must give the next
episode count zero while retaining the completed episode's terminal observation
and count for metrics.

Without this feature, histories with different action counts could present
identical observations but receive different compensated terminal rewards.
Both turn and action count are necessary: they encode different preferences.

Use observation version 2, reward version 2, and configuration version 2;
retain action version 1 and engine/replay versions. Add explicit named reward
presets to the serialized configuration:

- `legacy`: original +1/-1 terminal task reward and unchanged shaping.
- `turn-damage-v2`: the exact formula above.

Both presets in the new code use the 36-feature observation. Record the preset
and resolved coefficients in manifests, checkpoints' companion metadata,
evaluation reports, and reward sidecars. Use an explicit training CLI choice
for the experiment; evaluation recovers its configuration from the manifest.
Freeze gamma at 0.99 for both comparison arms. Validate finite, bounded reward
parameters and compensation, including any configuration path that permits
another gamma; fail clearly instead of allowing overflow.

Reject old 35-feature checkpoints in the new inference/resume path with a clear
version error. Start all comparison runs from fresh weights. Do not pad inputs,
transfer old weights, or relabel the old run as compatible. Historical reports
and engine replays can be read without loading the old policy; if new inference
from an old checkpoint is needed, use its recorded source revision and lockfile
in an isolated checkout. Preserve original artifacts and reports.

## 4. Ordered implementation tickets

These are R06 follow-up tickets, not replacements for completed R01–R05.
For each code ticket: run focused tests, the full RL-enabled suite and Ruff,
review the diff, update `IMPLEMENTATION_PROGRESS.md`, and make a local commit.

### RE01 — Reward and observation contracts

Update `rl/config.py`, `rl/observation.py`, `rl/rewards.py`, and `rl/env.py`, plus
their direct consumers and tests. Keep the scoring and transition reward
functions pure. Put the action bound in one suitable RL contract location so
observation/reward imports do not create a circular dependency with the env.

Acceptance:

- Both reward presets implement their specified equations, and v2 exposes
  outcome score and compensation factor separately for diagnosis.
- Count is correct at reset, each accepted action, terminal transition, invalid
  fallback, and vectorized reset; existing feature indices and masks are stable.
- Scripted engine events, states, capture turn, and action sequence are unchanged.
- Configuration round-trips, preset validation, and incompatible checkpoint
  rejection are covered. The default/configuration behavior is documented.

### RE02 — Reporting and experiment controls

Update `rl/train.py`, `rl/evaluate.py`, checkpoint configuration handling in
`rl/baselines.py`, budget accounting in `rl/experiment.py`, and relevant tests.
Expose the preset in training and make
resume require an exact preset/configuration/contract match.

Add episode outcome score, discounted task/shaping/total returns, and terminal
compensation to diagnostics. Existing undiscounted returns remain explicitly
labeled. Retain transient zero-HP tracking. Add capture-only action statistics,
timeout final-HP statistics, damage-at-timeout frequency, and move/melee/ranged/
EndTurn counts. Preserve missing historical fields as unavailable, not zero.
Version changed evaluation/sidecar schemas and distinguish older report input
from current model-loading contracts.

Acceptance:

- Logged discounted task return matches S and discounted shaping is near zero
  on complete v2 episodes; vectorized episode accounting resets correctly.
- Save/load and same-preset continuation work; mismatched continuation fails.
- Both presets use identical training settings, observation/action contracts,
  initialization procedure, evaluation schedule, and checkpoint ranking.
- Ranking stays deterministic capture, then stochastic capture rate, then
  fewer successful capture turns. Keep the existing earliest-checkpoint tie
  behavior. Damage and reward do not select a substitute "successful" model.
- Initial, latest, and selected checkpoints remain distinct. This matters
  when all checkpoints fail: the selected one can still be the initial network.
- Add backward-compatible accounting for standalone evaluation time to the
  shared ledger, preserving existing entries and charging each operation once.
  Check remaining time before evaluation batches and report an incomplete
  comparison if the cap prevents completion.

### RE03 — Comparison report and preflight

Add a small report utility that reads saved per-episode evaluation data from
old and new runs without requiring compatible checkpoint loading. Compare
common training-action checkpoints and label unmatched checkpoints explicitly.
Summarize results per seed and arm; produce capture, capture-turn, timeout-HP,
and episode-action curves under ignored `outputs/rl/`.

Acceptance:

- Historical input reproduces the reported 0/50 final validation captures and
  139.88 mean actions, and handles the unavailable historical transient count.
- Empty capture sets produce unavailable capture-turn/action metrics, not zero.
- Comparison never treats larger raw return across reward versions as evidence
  of better gameplay. Optional rescoring uses complete recorded outcomes and
  is labeled offline scoring, not evidence of learning under that reward.
- Scripted, random-legal, and fresh untrained baselines execute with both
  presets. Fixed-seed untrained policies have identical initial parameters and
  actions across presets; only their reward measurements differ.
- A short automated training smoke proves finite updates and fresh-process
  reload, without treating stochastic capture as a unit-test requirement.

## 5. Tests that establish the intended incentives

Test behavioral properties independently of the implementation formula:

1. **No benefit from delaying an identical loss:** compare a 20-action EndTurn
   timeout with a legal long timeout at the same final city HP; their v2
   discounted returns match. Legacy returns retain the expected difference.
2. **Turn priority:** across permitted score inputs, any one-turn earlier win
   outranks any possible action-count improvement in the later turn. Confirm
   representative complete legal trajectories as well as score boundaries.
3. **Action preference:** holding capture turn fixed, fewer actions improves
   score; it does not restrict interleaving or legal unit coordination.
4. **Partial credit:** deadline score increases monotonically with final damage;
   even maximum damage without capture scores below every capture. Verify the
   actual final EndTurn healing is included in the HP used for reward.
5. **Capture semantics:** ranged zero HP is nonterminal and receives no win
   reward; subsequent legal melee capture does. All-dead receives -1 score.
6. **Shaping:** full discounted shaping telescopes to zero for capture, timeout,
   and all-dead episodes starting with an undamaged city. Damage/healing cycles
   create no extra discounted shaping return. Do not reset Phi at PPO buffer
   boundaries or invent terminal transitions on a training-budget cutoff.
7. **Count/discount indexing:** count before the first action is zero, terminal
   action is n, and discount exponent is n-1. Verify full discounted return
   against the independently computed terminal score, including long episodes.
8. **Numerics and integration:** finite float32-compatible observations/rewards
   across the legal bounds; Gymnasium/SB3 checks; mask equivalence; reward
   decomposition; version errors; unchanged state/count on invalid requests;
   independent vectorized counters; evaluation preserves training RNG state.

Development checks, after each implementation ticket:

```sh
uv run --locked --group rl pytest <focused-test-files>
uv run --locked --group rl pytest
uv run --locked --group rl ruff check .
uv run --locked --group rl ruff format --check .
git diff --check
```

`<focused-test-files>` is a placeholder for that ticket's tests. Long training
experiments remain separate from pytest.

## 6. Experiment sequence and budget

Use the existing experiment ledger rooted at
`outputs/rl/r06-seed0-20261013/`, with new uniquely named run subdirectories.
Append budget charges; do not reset its cap or overwrite earlier run entries.
The recorded pilot used 249,856 training actions and 484.35 seconds, leaving
2,750,144 actions and 6,715.65 seconds under the 3M-action/two-hour limits.
Recheck live totals before each run. Training-run wall time includes in-run
validation; record additional standalone evaluation/report time separately
and include it in the overall wall-time budget rather than treating it as free.

### Stage A — New reward seed-0 smoke and pilot

Start a fresh v2 seed-0 model. Request 10,000 training actions for the smoke;
the current 1,024-action rollout gives 10,240 actual actions. Check finite
diagnostics, zero invalid requests, reward identities, and fresh-process reload.
If these pass, continue the same preset for 239,000 requested additional actions,
giving 239,616 additional and 249,856 cumulative actions, matching the historical
pilot. Preserve and label the two segments and restarted sampling streams.

Evaluate at initialization and approximately every 25,000 cumulative actions,
using the existing 50 validation sampling seeds (10000–10049), plus one
deterministic episode. Record actual checkpoint steps, including segment-end
evaluations. Inspect latest and selected checkpoints and representative replays.

### Stage B — Matched old-reward control

Train a fresh seed-0 `legacy` preset with the same new 36-feature observation,
same initialization seed, settings, segment schedule, and 249,856-action budget.
Verify initial weights match the new-reward arm. Equal seeds do not imply
identical trajectories after learning starts; diverging updates are expected.

This yields three distinct comparisons:

| Comparison | What it can establish |
| --- | --- |
| New pilot vs saved v1 pilot | Practical change relative to previous results, with an observation/network-input confound |
| New pilot vs fresh legacy control | Reward effect with the observation and training procedure held fixed |
| Each trained arm vs its own initial checkpoint | Whether training improved that arm |

Compare both latest-at-budget behavior and selected-checkpoint behavior. Do not
compare the old initial selected network only against the new latest network.
The saved v1 pilot's final latest validation is 0/50 captures, no final damage,
and 139.88 actions/game; its selected checkpoint remains the initial network.

**Review boundary after A and B:** write the first comparison report before
spending the remaining budget. If capture appears, or damage improves without
capture, distinguish those results explicitly. If neither appears, inspect
replays and diagnostics before proposing another change. No automatic increase
in coefficients, curriculum, architecture, or budget.

### Stage C — Conditional three-seed comparison

If the pilot supports continuing after review, freeze all settings and add
training seeds 1 and 2 for both presets at the same 249,856-action budget and
segmentation. Report all three seeds per arm, including unsuccessful seeds.
This compares a reward package; separate ablations would be required to assign
credit to compensation, turn preference, damage credit, or the action bonus.

Six fresh matched runs total 1,499,136 actions. Including the historical pilot
and the completed 1,024-action v2 preflight gives 1,750,016 actions, leaving
1,249,984 under the existing cap before any other charges. The wall-time limit
can still stop work earlier. Do not automatically
spend the remainder on unequal arm extensions. Any extension needs an explicit
matched-budget design, or must be labeled a follow-up learning attempt.

After configuration and checkpoints are frozen, use the reserved 200-episode
final bank (20000–20199) once per selected checkpoint in both arms. This bank
must not guide further tuning. The original demonstration target remains:
at least 2/3 new-reward seeds achieve deterministic capture and at least 90%
stochastic capture, with improvement over their initial networks.

## 7. Report and interpretation

Primary results are deterministic capture and stochastic capture rate. Report
95% Wilson intervals for each checkpoint's stochastic rate and individual
training-seed results; do not pool sampled episodes as though they were hundreds
of independent training runs. With three training seeds, conclusions about
training reliability remain limited. These are repeated attempts on one map,
not evidence of map generalization.

Report capture turns and actions only among successful episodes, including
sample counts and mean/median. Faster conditional wins can coexist with a lower
capture rate, so inspect both. For timeouts report final HP/damage distribution,
fraction with any damage, transient zero-HP frequency, and action mix. Report
all-dead outcomes separately. Plot against actual training actions; include
wall time as a compute-cost comparison, not the primary matched budget.

Retain native reward curves as diagnostics, labeled by preset. Higher reward
under the new formula alone proves nothing about improved play. Damage-only
improvement is evidence of progress toward attacking, not successful capture.
Use replays to look for waiting until turn 20 to attack, movement loops, lost
warriors, ranged-only zero-HP states, and risky fast captures.

Deliver a Markdown comparison report linked to manifests, per-episode metrics,
curves, and verified replays. Include exact commands actually used, source and
lockfile provenance, preset/contract versions, charged budget, failures, and
any missing historical metrics. Update the progress log at each implementation
ticket and experiment stage. Stop at the agreed experiment review boundary;
R07 demonstration work follows the R06 results review.
