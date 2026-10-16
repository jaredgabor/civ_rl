# MM01 contract review: dynamic candidate scorer

Date: 2026-10-15  
Status: proposed contracts frozen for review; no implementation or training

This review resolves MM01 from `MODEL_MIGRATION_IMPLEMENTATION_PLAN.md`. It
defines the first candidate-scorer interface precisely enough for MM02–MM05 to
implement without silently changing the representation. Approval freezes these
values for the initial comparison. A later change requires a version bump.

## 1. Versioned contract summary

| Contract | Frozen value |
| --- | --- |
| Model family/version | `candidate_scorer` / 1 |
| Outer observation contract | version 4, candidate Dict |
| State sub-observation | existing version 3, 193 `float32` values |
| Candidate-index action contract | version 2 |
| Candidate descriptor/order/key/snapshot | version 1 for each |
| Candidate capacity | `K_max = 256` |
| Descriptor width | `D = 42`, `float32` |
| Key width | `F = 7`, `int32` |
| Reward contract | existing version 2, `turn-damage-v2` |

The legacy model retains observation version 2 or 3 and fixed-catalog action
version 1. No candidate checkpoint is interchangeable with a legacy checkpoint.

## 2. Candidate descriptor v1

All values are finite and in `[-1, 1]`; all except cube-coordinate deltas are
in `[0, 1]`. Presence flags make zero-filled absent fields unambiguous. Actor,
target, rules, terrain, and movement data are read from the current observable
state. Candidate order, candidate index, unit ID, city ID, legacy catalog ID,
future outcome, and simulated combat damage are not features.

| Index | Feature | Encoding |
| ---: | --- | --- |
| 0–3 | action kind | one-hot move, melee, ranged, EndTurn |
| 4 | actor present | binary |
| 5–7 | actor type | one-hot warrior, slinger, archer |
| 8–9 | actor relative owner | one-hot active side, opponent |
| 10 | actor HP | `hp / max_hp` |
| 11 | actor movement | `movement_remaining / base_movement` |
| 12–14 | actor flags | moved, attacked, can-capture-city |
| 15–16 | actor coordinate | `row / 5`, `col / 5` |
| 17–18 | subject presence | destination present, attack target present |
| 19–21 | subject kind | one-hot tile, unit, city |
| 22–23 | subject coordinate | `row / 5`, `col / 5` |
| 24 | subject HP | `hp / max_hp`; zero for a destination tile |
| 25 | subject owner present | binary |
| 26–27 | subject relative owner | one-hot active side, opponent |
| 28–31 | subject-tile terrain | one-hot ocean, plains, hills, mountains |
| 32 | subject-tile woods | binary |
| 33 | actor–subject relationship present | binary |
| 34–36 | relative cube displacement | target cube minus actor cube, each component divided by 8 |
| 37 | hex distance | distance divided by the 6x6 maximum of 8 |
| 38 | move cost | quoted nominal cost divided by 4; zero for non-moves |
| 39 | river crossing | move edge has a river |
| 40 | full-movement river crossing | movement quote uses the full-movement exception |
| 41 | movement after move | quoted remainder divided by actor base movement; zero for non-moves |

“Subject” means a move destination or an attack target. Its terrain/woods
features describe the tile under that destination or target. For EndTurn every
field after the action one-hot is zero. Relative displacement uses the engine's
odd-row-offset-to-cube conversion, not raw offset-coordinate subtraction.

The normalizers are deliberately tied to the current 6x6 benchmark. Descriptor
v1 rejects other map dimensions rather than clipping values. The largest legal
v1 move cost is 4: hills or woods cost 2 plus a river surcharge of 2. A normal
river crossing and a full-movement exception are distinguishable.

Unit targets are reserved in the representation but rejected by descriptor v1,
because current legal discovery and combat support only city targets. Ocean,
woods, and archers are representable, although the initial comparison's state
contract and suite do not use them.

## 3. Lossless action key v1

Each key is the seven-integer tuple

```text
(action_kind, actor_id, end_turn_owner, subject_kind,
 subject_id, destination_row, destination_col)
```

Codes and bounds are:

- action kind: move `1`, melee `2`, ranged `3`, EndTurn `4`;
- subject kind: none `0`, tile `1`, unit `2`, city `3`;
- owner: engine owner code `1` or `2`;
- actor ID: `0..19`; subject entity ID: `0..19` for units and `0..9`
  for cities; coordinates: `0..5`;
- `-1` is the absent-field and padded-row sentinel.

The exact forms are:

```text
Move:         (1, unit_id, -1, 1, -1, row, col)
MeleeAttack:  (2, unit_id, -1, target_kind, target_id, -1, -1)
RangedAttack: (3, unit_id, -1, target_kind, target_id, -1, -1)
EndTurn:      (4, -1, owner, 0, -1, -1, -1)
Padding:      (-1, -1, -1, -1, -1, -1, -1)
```

Keys round-trip to current typed actions without engine lookup. Bounds match
the default engine entity capacities and benchmark map; overflow is an error.
The key is audit/execution identity and is never a neural-network input.

## 4. Canonical ordering and decision identity

Normal candidate lists are sorted lexicographically by the key above. This
groups moves, melee attacks, ranged attacks, and finally EndTurn; within a kind,
unit and target/destination fields provide stable ordering. Discovery duplicate
keys are an error—no action is silently discarded. EndTurn must be the final
live candidate.

Ordering is for reproducibility only. Permuting candidate rows and remapping
the selected index must permute logits/probabilities while preserving values,
typed action, and log probability.

`CandidateSnapshot` v1 contains episode identity, accepted-action count,
ordered typed actions, keys, descriptors, state digest, decision digest, and
all four candidate contract versions. Arrays are immutable internally.

- State digest: SHA-256 over episode identity, the canonical replay-state
  encoding, and accepted action count.
- Decision digest: SHA-256 over version labels, state digest, and the exact
  ordered little-endian `int32` key and `float32` descriptor bytes.

The digest is debug identity, not a feature. A checked helper can reject a
stale `(decision_digest, index)` pair; bare Gym `step(index)` remains a
synchronous current-list operation.

## 5. Candidate Dict observation v4

| Key | Shape and dtype | Space and padding |
| --- | --- | --- |
| `state` | `(193,) float32` | `Box(0, 1)`; unchanged state v3 |
| `candidate_features` | `(256, 42) float32` | `Box(-1, 1)`; invalid rows all zero |
| `candidate_keys` | `(256, 7) int32` | field-validated; invalid rows all `-1` |
| `candidate_mask` | `(256,) int8` | binary; first M entries are 1 |

The action space is `Discrete(256)`. `action_masks()` returns a fresh boolean
copy of the cached mask. A live state must have `1 <= M <= 256`; terminal
states have `M = 0`, an all-false mask, padded keys, and zero descriptors.
Capacity overflow fails before installing or mutating a decision; truncation
and heuristic pruning are forbidden.

The three-unit, one-city benchmark has at most 22 simultaneous candidates
(six moves plus one city attack per unit, then EndTurn), so 256 has ample
headroom. It is not a claim of arbitrary-army support. MM02 separately tests
larger existing-engine rosters and MM04 tests synthetic tensors with more than
115 valid rows.

The observation mask and MaskablePPO rollout mask must match exactly. PPO
stores raw pre-action Dict arrays and selected indices; optimization never
rebuilds historical candidates from a live engine. `candidate_keys` remains in
the raw buffer for audits but the policy adapter must exclude it from every
learned computation.

## 6. Network and checkpoint metadata

The initial network is:

```text
state encoder: 193 -> 64 -> 64       Tanh after hidden layers
action encoder: 42 -> 32             Tanh
scorer:         96 -> 64 -> 1        Tanh after 64; raw final logit
critic:         193 -> 64 -> 64 -> 1 Tanh after hidden layers
```

State/action embeddings are concatenated per candidate. The critic receives
only `state`. Hidden linear layers use orthogonal initialization with gain
`sqrt(2)`, biases are zero, the scorer output gain is `0.01`, and critic output
gain is `1.0`. The expected trainable parameter count is 40,866; MM04 must
calculate and assert the implemented count rather than trusting this total.

Every manifest and serialized constructor records at least:

- model family/version and policy class;
- outer/state observation versions and sizes;
- action, descriptor, key, order, and snapshot versions;
- `K_max`, descriptor/key widths, all network widths, activation and
  initialization identifiers, and measured trainable parameter count;
- reward/config versions, scenario family, suite digests, seed, lineage,
  checkpoint step/hash, and package/git provenance.

Exact resume rejects any mismatch, including `K_max`. Legacy and candidate
factories/loaders remain separate. Candidate training begins from fresh weights;
no legacy parameter or optimizer transplant is part of this experiment.

## 7. Model-input limitations and hypothesis

The state sub-observation still hard-codes two warriors (IDs 0 and 1), one
slinger (ID 2), one defender city, a 6x6 board, and a 20-turn benchmark. It
supports plains, hills, mountains, and rivers but not woods/ocean in state v3.
Consequently, this model does **not** observe arbitrary additional units or
cities even though action keys/descriptors avoid three-unit identity one-hots.
Larger-roster work in MM02 proves adapter behavior only, not policy support.

The candidate scorer hypothesis is that shared state–action scoring supplies a
better inductive bias and improves sample efficiency/generalization across
actions and layouts. It remains independent from curriculum and reward-shaping
hypotheses. Descriptors add explicit relational and movement features, so the
comparison tests a representation package—not only a different final layer.
Software correctness can pass even if gameplay learning does not improve.

## 8. Controlled benchmark protocol

MM06 must generate and freeze new validation/final banks before substantive
training. Existing Step 1/2 final banks are consumed and may appear only as
labeled historical diagnostics.

The primary comparison has four fresh lineages:

| Arm | Seeds | Maximum cumulative actions per lineage |
| --- | --- | ---: |
| Legacy 193-input / 115-output MLP | 0, 1 | 500,736 |
| Candidate scorer v1 | 0, 1 | 500,736 |

The combined training cap is 2,002,944 actions and 10,800 charged seconds,
including smoke, restart, training, and evaluation overhead. Segment charges
must sum to—not supplement—the per-lineage maximum. Run matched 10,240-action
smokes, then continue both seed-0 arms to 249,856 cumulative actions and review.
Only after approval continue seed 0 and train seed 1 to their caps. Record and
verify every parent hash, cumulative step, optimizer lineage, and ledger charge.

Hold constant the engine, training layouts and 75/20/5 terrain/open/canonical
mixture, reward v2, PPO hyperparameters, evaluation cadence, checkpoint gates,
seed labels, and action budgets. Do not add curriculum or new shaping. Report:

- parameter count, throughput, wall time, valid-candidate counts and normalized
  entropy;
- matched-action capture curves and final terrain/open/canonical capture;
- terrain-profile and distance results, invalid requests and failure modes;
- lineage audits, frozen-checkpoint hashes, and typed-action replay checks.

The gameplay targets remain Step 2's 90% overall capture, 80% in every profile
and distance stratum, and retention gates. Report interface correctness,
relative learning evidence, and target attainment separately. Two seeds can
support a decision but not a strong general claim of PPO superiority.

## 9. Review boundary

MM01 changes no code and authorizes no training. Review the 42 descriptor
fields, seven-field key, `K_max = 256`, model metadata/architecture, input
limitations, and comparison protocol above. MM02 must not begin until these
contracts are accepted or revised.
