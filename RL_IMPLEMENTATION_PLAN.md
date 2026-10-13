# Civ-RL: first learned city-capture policy

R06 follow-up: `RL_REWARD_EXPERIMENT_PLAN.md` specifies the turn-aware reward,
36-feature observation, verification work, and matched comparison with the old
reward. RE01–RE03 are implemented. The v1 reward and 35-feature observation
described below remain the historical design; the matched pilots are pending.

Status: approved by the user, including the clarification that unit actions may
be freely interleaved. R01–R04 are authorized for implementation; larger training
runs remain after that review boundary. Progress is recorded separately in
`IMPLEMENTATION_PROGRESS.md`.

Prepared against engine commit `2800ff5`, the T15 readiness audit, and the
current Python 3.13/uv project. Engine validation at that milestone was 157
passing tests. The engine, renderer, and replay are ready to be consumed by a
separate RL layer.

## 1. What we are trying to demonstrate

Train a policy from scratch that can capture the existing isolated city using
the two warriors and one slinger in `InitialSiegeScenario`. Preserve the fixed
6×6 layout, 20-turn limit, healing, retaliation, movement budgets, and melee-only
capture. The defender remains a passive city without walls or ranged attacks.

The first demonstration is deliberately narrow: learning to solve this one
scenario. A policy can learn a useful sequence for a fixed map without learning
general tactical reasoning. We will make that distinction explicit in the
results. Random maps, alternative starting positions, active defenders, and
self-play belong to subsequent experiments.

The learning loop will be:

1. Encode the current board as a small numerical observation.
2. List which unit/actions are currently legal.
3. Let the policy choose one legal action for any unit, or `EndTurn`.
4. Apply it through `Game`, return the new observation and a reward.
5. Collect many such transitions and update the policy with MaskablePPO.
6. Evaluate saved policies, inspect their replays, and measure actual captures.

The policy chooses **which unit and what action together at every step**. It can
move unit 0, move unit 2, then return to unit 0 within the same turn. There is no
unit-selection phase, required unit order, or connection to the HUD's display
focus. One RL step is one engine action, not one unit's whole turn or one side's
whole turn.

## 2. Recommended first implementation

Use Gymnasium for the environment interface, Stable-Baselines3 plus
`sb3-contrib` for MaskablePPO, and PyTorch for the small neural network. Begin
with a fully observed numeric state and a two-layer multilayer perceptron
(MLP). Images remain a debugging aid. No recurrent network is needed when the
observation includes the current movement, action flags, and turn.

MaskablePPO supports discrete actions and excludes masked actions during
sampling. Its documentation also requires mask-aware evaluation; inference
must be given the current mask. [MaskablePPO documentation](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html).

Start on the local CPU. SB3 recommends CPU use for PPO with an MLP; benchmark
the actual wrapper before considering accelerator or process complexity.
[SB3 PPO documentation](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html).

### Environment installation

Add an explicit `rl` dependency group containing `gymnasium`,
`stable-baselines3`, `sb3-contrib`, `torch`, and `tensorboard`. Keep the existing
dev group for pytest, Ruff, IPython, and Jupyter. An explicit group keeps the
large training dependencies optional for engine-only work. uv supports this
through `uv add --group` and group selection when running commands.
[uv dependency groups](https://docs.astral.sh/uv/concepts/projects/dependencies/#dependency-groups).

During implementation, resolve compatible **stable releases**, record their
exact versions in `uv.lock`, and check imports plus a tiny library-provided toy
environment learning run on this Mac. The Civ-RL training smoke run follows in
R05. Do not copy version numbers from a documentation page's development banner.
The existing Python 3.13 pin and NumPy constraint must be checked against the
resolved stack; installation compatibility has not been established by this
planning work. If resolution requires changing them, document the reason and
rerun the engine suite before training. The official SB3 installation guidance
is the starting compatibility reference.
[SB3 installation](https://stable-baselines3.readthedocs.io/en/master/guide/install.html).

Proposed installation command, to be run during R01:

```sh
uv add --group rl gymnasium stable-baselines3 sb3-contrib torch tensorboard
```

## 3. Environment and action contract

Create `rl/env.py` with a `CivSiegeEnv` that owns its own `Game`. The engine must
continue to import no RL libraries. All transitions go through `Game.apply()`;
the wrapper derives observation, reward, and diagnostics from snapshots/events.

Use Gymnasium's `reset(seed=..., options=...) -> (observation, info)` and
`step(action_id) -> (observation, reward, terminated, truncated, info)` contracts.
Call `super().reset(seed=seed)` and seed the owned game reproducibly; record the
actual engine seed used for each episode. Rendering defaults to off, with
optional `rgb_array` output using `DebugRenderer`.
[Gymnasium environment API](https://gymnasium.farama.org/api/env/).

### Fixed action catalog: 115 slots

Use `Discrete(115)` for the initial three-unit, one-city contract. Reserve 38
slots per stable unit ID, followed by one global `EndTurn`:

| Action ID | Meaning |
| --- | --- |
| `38*u + 6*r + c`, for `u=0..2`, `r,c=0..5` | `Move(u, (r, c))` |
| `38*u + 36` | `MeleeAttack(u, CITY, 0)` |
| `38*u + 37` | `RangedAttack(u, CITY, 0)` |
| `114` | `EndTurn(ATTACKER)` |

Absolute destination slots keep the meaning of an index constant. Most slots
will be masked: nonadjacent destinations, occupied tiles, attacks of the wrong
type, exhausted/dead units, and so on. A 115-output network is still small.
This avoids giving indices different meanings as the legal-action list changes.
Dead unit IDs retain their slots throughout the episode.

Implement `action_masks()` inside the environment, returning a Boolean array
of length 115. Encode every action from `Game.legal_actions()` into this catalog.
That set must equal the true mask positions exactly; do not reimplement
movement, combat, or line-of-sight rules in the wrapper. Recompute after every
accepted action. Keep `EndTurn` available whenever the engine allows it,
including when units still have movement. On a terminal state, return all false
and require reset before another step. Vectorized auto-reset must expose the
next episode's mask before another policy decision.

Masking tells the policy what is possible, not what is tactically good. It must
not hide legal but unwise moves or prevent an early `EndTurn`.

### Invalid requests and checker compatibility

Proposed wrapper behavior: an integer inside the catalog that is currently
masked out returns the unchanged observation, reward `-1`, neither done flag,
and `info["invalid_action"]=True`. It does not call `Game.apply`, advance the
turn, or append an engine action/event. Malformed/out-of-range action IDs and
calls after episode completion raise a clear error. Normalize NumPy integer
actions to Python integers at the boundary; reject booleans.

This fallback lets generic environment checkers exercise the interface:
`check_env` samples actions without respecting masks, as documented by
SB3-Contrib. [MaskablePPO checker note](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html).

Training and evaluation harnesses must treat any `invalid_action=True` as an
integration error and stop the run. Such transitions must never be silently
learned from by the masked agent. Test the fallback separately from legal-play
reward calculations. It does not change the engine's rejection guarantee.

## 4. Observation contract: 35 float values

For this fixed benchmark, use `Box(0, 1, shape=(35,), dtype=float32)` and
`MlpPolicy`. Put the three units in stable ID order, followed by city state and
the current turn. Copy values into a fresh array on each step/reset.

| Block | Values | Count |
| --- | --- | --- |
| Each unit, repeated for IDs 0, 1, 2 | Row/5; column/5; HP/max HP; MP/base MP; alive; moved this turn; attacked this turn; three type indicators (warrior, slinger, archer) | 10 × 3 |
| City 0 | Row/5; column/5; HP/max HP; active/uncaptured | 4 |
| Time | Current turn/20 | 1 |

Retain a dead unit's last position/type and zero HP/MP; its alive flag makes its
status unambiguous. Moved/attacked flags are necessary for healing and action
eligibility. City HP zero is distinct from capture because the active flag
remains true until melee capture. Time is observed because the deadline changes
the value of waiting and healing.

The full board is visible. Terrain, rivers, ownership, strengths, and healing
constants are fixed in the canonical benchmark, so they need not be repeated
in every observation. This compact encoding is sufficient **only for the
specified fixed map/rules/roster**. The public v1 wrapper must validate that
scenario contract and reject unsupported variants. If we later vary maps or
rules, extend and version the observation before training on them. Use internal
test fixtures for edge cases; do not imply that the trained policy supports
those fixtures.

Do not include scripted next actions, future outcomes, replay positions, event
text, RNG state, or HUD focus. Version the feature order and normalization
alongside the action catalog, so incompatible checkpoints fail to load clearly.

## 5. Rewards and episode endings

### Proposed reward

Begin with a primary task reward of `+1` for city capture, `-1` for an engine
loss, and `0` for other legal actions. Add a modest potential-based signal that
provides feedback for reducing city HP while preserving the underlying
discounted objective:

```text
Phi(s) = 0.5 * (1 - city_hp / city_max_hp)  for nonterminal states
Phi(s) = 0                                for terminal states

reward = task_reward + gamma * Phi(next_state) - Phi(current_state)
gamma = 0.99, shared with PPO
```

Use snapshots before and after the complete engine action, including any
healing triggered by `EndTurn`. For example, 100 → 75 city HP produces a shaping
reward of `0.12375`. Capturing an already-zero-HP city produces `1 - 0.5 = 0.5`.
Damage followed by healing cannot generate an accumulating discounted shaping
bonus: the potential differences telescope, and terminal potential is zero.
This is the purpose of the potential-based construction.
[Ng, Harada, and Russell, 1999](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf).

Avoid separate bonuses for repeatedly attacking, moving closer, or keeping
units alive in the first experiment. These could reward behavior that conflicts
with capture. Gamma discounts rewards per engine action; among successful runs
it favors earlier capture. This is not a promise of the fewest possible turns.
Use capture itself as the success metric. Log task reward and shaping reward
separately.

Keep `shaping_weight=0` available for a sparse-reward comparison. A controlled
comparison is useful after the first success, but is not a prerequisite for the
initial demonstration. The scripted victory is a test/baseline; it is not
behavioral-cloning data or a policy override.

### Approved deadline decision

The old T10 ticket says to map the turn limit to truncation. I recommend
revising that instruction for the RL wrapper:

| Engine outcome | `terminated` | `truncated` | Task reward |
| --- | --- | --- | --- |
| City captured | true | false | +1 |
| All attackers destroyed | true | false | -1 |
| Turn 20 ends without capture | true | false | -1 |
| Ongoing | false | false | 0 |

The engine already defines failure at the end of turn 20. This is an intrinsic
finite deadline, with time included in the observation. Gymnasium distinguishes
that terminal condition from an external interruption, which is a truncation
and typically requires value bootstrapping. The proposed mapping follows that
distinction without changing engine gameplay.
[Gymnasium time-limit guidance](https://gymnasium.farama.org/main/tutorials/handling_time_limits/).

The user approved this correction; reconcile the old ticket wording in R01.
For an actual external rollout cutoff, retain
the continuation observation/potential and bootstrap appropriately; do not
pretend it is a gameplay loss. Reaching PPO's rollout-buffer length is also not
an episode ending. A wall-clock training budget stops training without adding
fictional actions or losses to the engine.

No additional ordinary episode time limit is needed: in this benchmark at most
six unit actions consume the total six movement points per turn, plus one
`EndTurn`. Legal play is bounded by 140 actions across 20 turns. An overrun or
invalid-action loop is a harness bug to report, not a new rule to learn.

## 6. Training recipe and experiment budget

Use a small, explicit initial configuration. These are starting parameters,
not claims that tuning is complete:

| Setting | Initial value |
| --- | --- |
| Algorithm / policy | MaskablePPO / MlpPolicy |
| Policy and value networks | Two hidden layers of 64 units each, Tanh |
| Device / PyTorch threads | CPU / initially 1 thread; measure throughput |
| Environments | 4 independent environments in `DummyVecEnv` |
| Rollout | 256 steps per environment = 1,024 transitions per update |
| Batch size / update epochs | 64 / 10 |
| Learning rate | 0.0003 |
| Gamma / GAE lambda | 0.99 / 0.95 |
| Clip range / entropy coefficient | 0.2 / 0.01 |
| Value coefficient / maximum gradient norm | 0.5 / 0.5 |
| Normalization wrappers | None initially; observations are already scaled |
| Independent training seeds | 0, 1, 2 |

`DummyVecEnv` runs sequentially in one process. Four environments organize
rollouts and supply different sampled trajectories; they do not promise a
fourfold speedup. Use separate game instances. Different seeds affect network
initialization and action sampling, but do not randomize the current scenario.
Consider subprocess workers only after profiling shows a benefit.

Proposed staged budget:

1. A 10,000-transition smoke run to verify updates, logs, masks, and checkpoint
   reload. This is not expected to prove learning.
2. A pilot of up to 250,000 transitions on training seed 0, with evaluation
   approximately every 25,000 aggregate transitions. Inspect both successes
   and failures before spending more compute.
3. If promising, allow up to 1,000,000 transitions per training seed, including
   the pilot's contribution. Freeze the configuration and checkpoint-selection
   rule before the three-seed confirmation experiment. If the configuration
   changes, previous runs remain labeled pilot runs.
4. Proposed total first-experiment cap: 3,000,000 transitions and two hours of
   wall time, whichever is reached first, counting pilots/restarts. Stop early
   on the success criterion. If the cap prevents completion, report an
   incomplete experiment rather than claiming a negative result.

The existing 1,109–1,375 engine actions/second measurement is only a baseline.
At that rate one million raw actions alone would take about 12–15 minutes;
observation construction, masking, inference, optimization, logging, and
evaluation add overhead. Measure the wrapped training speed before estimating
the full run. Budget extensions or scope-changing curricula should be reviewed
after the first report.

## 7. Baselines, evaluation, and what counts as success

First run the known winning script through the wrapper and compare every
decoded action, engine event, and final state to the existing golden trace.
Its result proves the RL interface can express a win. The known turn-3 script
is a reference, not a proven optimal solution.

Then evaluate both a uniformly random legal-action policy and the untrained
network, recording capture rate, outcome reason, and episode length. Always
sample random actions from the mask. These baselines distinguish learning from
a scenario that happens to be easy for random play.

During training, evaluate on separate environment instances without updating
weights. Use the mask-aware evaluation utilities/callbacks, and pass masks for
each explicit prediction. If evaluation is scheduled via vectorized callbacks,
scale the callback frequency so it corresponds to aggregate transitions.
[MaskablePPO evaluation guidance](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html).

Use two distinct evaluation modes:

- **Deterministic policy:** take the highest-probability legal action. One run
  on the fixed deterministic setup establishes whether that checkpoint has a
  winning sequence. Repeating it 100 times is not 100 independent tactical tests.
- **Stochastic policy:** sample from the masked policy for 200 final episodes
  with recorded, held-out action-sampling seeds. Report capture proportion and
  a 95% Wilson interval. Resetting only the game seed is insufficient; explicitly
  seed the policy's sampling RNG for each evaluation episode. Evaluate baselines
  with the same protocol.

For checkpoint selection, use a separate fixed validation bank (for example,
50 stochastic episodes plus one deterministic rollout per evaluation). Prefer
deterministic capture, then stochastic capture rate, then fewer successful
capture turns as a tie-breaker. Reserve the 200-episode final bank for the
selected checkpoint; do not keep tuning against it. Save and restore training
RNG state around in-process evaluation, or evaluate in a separate process, so
callbacks do not perturb training randomness.

Proposed acceptance levels:

| Level | Evidence required |
| --- | --- |
| First learned win | A trained, reloaded checkpoint captures with deterministic inference; a verified replay shows the sequence. Compare to its untrained checkpoint. |
| Main milestone | At least 2 of 3 independent training seeds produce deterministic capture and at least 90% stochastic capture on their 200-episode final evaluation. Report every seed, learning curves, and baseline comparisons, including failures. |
| Later generalization claim | Requires separately specified unseen layouts/starts and a richer observation contract. Not established by this milestone. |

The 90% threshold is a proposed target. If results miss it, report how far they
got and diagnose the failure. A single lucky stochastic capture is useful
evidence to inspect, but does not satisfy the main milestone. Repeated resets
of this fixed scenario measure policy sampling reliability, not map diversity.
To claim learning, also show improvement over the initial network in capture
reliability, or capture efficiency if it already reliably wins. If no improvement
is observed, state that learning has not been demonstrated even if an untrained
policy happens to solve the scenario.

## 8. Diagnostics, artifacts, and replay

Keep all generated runs under ignored `outputs/rl/<run-id>/`. Store the
resolved config, training seed, Git commit/dirty status, lockfile hash, package
versions, observation/action/reward versions, scenario and rules, and checkpoint
selection criteria. Give different runs distinct directories; preserve pilots.

Log aggregate transitions, optimizer updates, elapsed time, throughput,
episode task/shaping/total returns, capture and timeout rates, capture turns,
action count, remaining attackers/HP, invalid requests, and zero-HP-but-uncaptured
city failures. Include policy entropy, approximate KL, and value diagnostics
from the trainer. Reward curves support diagnosis; captures are the outcome.

Save initial, latest, and selected model checkpoints plus TensorBoard/CSV
metrics. SB3 loading supports further training, but exact uninterrupted
trajectory continuation is a separate requirement; label resumed runs and do
not claim bit-for-bit continuation without testing all RNG/rollout state.

For the selected policy, save a verified engine replay and readable action log,
opening/damage/capture frames, and representative failure replays when present.
Keep RL rewards/action IDs in a sidecar linked to the engine replay digest;
do not change the engine replay schema merely to store training metadata.
Reload the checkpoint in a fresh process and reproduce its deterministic win.
Write a small results report explaining what the policy actually learned.

## 9. Ordered work and review boundaries

These are proposed RL tickets, separate from completed engine T01–T15. Each
coding ticket gets focused tests, the full applicable suite, Ruff checks, diff
review, and an update to `IMPLEMENTATION_PROGRESS.md`. Add `rl/**/*.py` to Ruff
coverage. Use local commits as with the engine milestones. Long stochastic
training runs are experiment commands, not routine pytest tests.

Run the full suite with `uv run --locked --group rl pytest`; use the same group
selection for Ruff commands so uv retains the installed training packages.
Engine-only tests must remain runnable without the RL group. Missing RL
dependencies may skip the optional RL test modules in that mode, but the full
RL validation job must have the group installed and must not silently skip
those tests.

| Ticket | Work and dependencies | Acceptance criteria |
| --- | --- | --- |
| R01 — Training environment | Resolve the `rl` dependency group and lockfile; validate CPU imports; create config/version conventions; reconcile the approved time-limit decision. | Locked RL and existing engine checks pass; resolved versions and reproducible commands recorded. No engine mechanics change. |
| R02 — Observation and action codecs | After R01, implement the 35-feature encoder, 115-action catalog, and exact legal mask. | Bounds/dtypes; ID round trips; no state mutation; mask equals encoded engine legality; dead/exhausted units and interleaved 0 → 2 → 0 actions covered; unsupported scenario rejected. |
| R03 — Gymnasium wrapper and rewards | After R02, implement reset/step/render, seed handling, outcomes, info, and pure reward function. | Gymnasium and SB3 checkers pass; golden victory matches engine; invalid fallback leaves state/history unchanged; no step after done; healing and zero-HP uncaptured city handled; potential reward telescoping tested with matching gamma and terminal potential zero. |
| R04 — Evaluation and baselines | After R03, implement masked random/scripted/untrained baselines, seed banks, metrics, checkpoint selection, and replay capture. | Known script wins through wrapper; all policies use masks; training/evaluation instances isolated; deterministic vs stochastic reporting distinguished; corrupted/incorrect action mapping fails clearly. **Review boundary: inspect the wrapper and baseline report before substantial training.** |
| R05 — Training harness | After R04, add MaskablePPO configuration, callbacks, logging, budgets, checkpoint save/load, and experiment manifests. | Short smoke run updates parameters with finite losses/rewards; zero invalid actions; fresh-process checkpoint inference works; stopping at the budget saves useful progress; actual wrapped throughput measured. |
| R06 — Learning experiment | After R05, run the bounded pilot and three-seed confirmation using the evaluation protocol. | Results for every seed, selected checkpoints, learning curves, and success/failure diagnosis. Meeting the main milestone is an empirical outcome, not guaranteed by correct code. If unmet, document it and propose one next experiment. |
| R07 — Demonstration and teaching handoff | After R06, prepare the results report and walkthrough. | A reproducible trained-policy evaluation command, verified successful replay when available, representative frames, comparison with baselines, and a plain-language explanation of observation, mask, reward, PPO updates, and the learned sequence. |

Suggested source layout:

```text
rl/
  actions.py       # fixed catalog and mask encoding
  observation.py   # versioned numeric features
  rewards.py       # task reward and potential shaping
  env.py           # Gymnasium adapter around Game
  config.py        # validated, serializable experiment settings
  baselines.py     # legal random and scripted reference policies
  evaluate.py      # evaluation CLI, metrics, replay artifacts
  train.py         # MaskablePPO runner, callbacks, budgets, checkpoints
tests/
  test_rl_*.py     # codec, wrapper, reward, and harness contracts
outputs/rl/        # ignored experiment artifacts
```

CLI targets (`rl.evaluate --baseline` was implemented through R04; training and
checkpoint evaluation were added in R05):

```sh
uv run --locked --group rl python -m rl.evaluate --baseline scripted
uv run --locked --group rl python -m rl.train --seed 0 --steps 10000 --output outputs/rl/<run-id>
uv run --locked --group rl python -m rl.evaluate --model outputs/rl/<run-id>/checkpoints/selected.zip
```

## 10. If learning stalls

First inspect the interface: can the winning script be expressed, are masks
exact, are all unit actions available each step, and do rewards/endings match
the specification? Then inspect failure replays: wandering, premature turns,
repeated healing, zero-HP cities without melee capture, or dead warriors leave
different clues. A surviving slinger makes an all-dead loss impossible in the
normal benchmark; losing both warriors does not add a new early termination.

Only after those checks should we change one training setting at a time
(exploration strength, rollout size, or budget), retaining the prior config and
results. If a simpler starting-position curriculum or imitation pretraining is
needed, propose it explicitly as a new experiment and still test the original
benchmark. Do not silently weaken the city, change capture rules, or report
curriculum success as success on the approved task.

## 11. Decisions for your review

| Decision | Recommendation |
| --- | --- |
| First learning goal | Solve the current fixed benchmark, then assess generalization separately. |
| Agent interface | Numeric 35-feature observation, 115 fixed action slots, legal-action masking, free interleaving across units. |
| Reward guidance | Capture/failure reward plus the small city-HP potential above; retain sparse reward as a comparison. |
| Turn-20 semantics | Approve terminal failure instead of the old ticket's truncation instruction. |
| Invalid masked requests | Unchanged-state penalty for checker compatibility; treat any occurrence in masked training/evaluation as a bug and stop. |
| Compute budget | Local CPU, staged pilot, three training seeds; initial aggregate ceiling of 3M transitions/two hours. |
| Success threshold | First deterministic learned win as an early result; main target is 2/3 training seeds with deterministic capture and ≥90% stochastic capture. |

The first implementation handoff should cover R01–R04. That gives us a checked
environment and measured baselines to review together before the larger runs.
