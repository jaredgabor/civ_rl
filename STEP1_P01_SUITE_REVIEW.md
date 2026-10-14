# Step 1 P01 review: proposed open-siege placement suite

Status: P01 implemented and validated, **suite proposed but not frozen**.
Review this coverage and feasibility audit before P02. No Step 1 policy
training, final-bank evaluation, engine-rule change, or P02–P07 work has begun.
The user's request to begin Step 1 supersedes the roadmap's earlier R07 order;
the placement plan's P01 review gate remains in force.

## Proposed suite

Generator seed/version: `20261013` / `1`; family
`open-siege-placements-v1`. Suite SHA-256 content digest:

```text
7202ad769defe1cec856b88df3ae6d365f40082000351253521dbf0ecc71f098
```

Generation used Python 3.13.15 and the existing `uv.lock` (SHA-256
`df0c58a69e4f348a23a890f371c1d32778caa929bc2aeedd6d2ddd4e3bac7f39`)
from base commit `7cceb0b`; the P01 generator source is included with this
review. The digest hashes canonical suite content, not JSON indentation.

The [suite manifest](outputs/rl/step1-p01-placements-v1-proposal/suite.json),
[coverage audit](outputs/rl/step1-p01-placements-v1-proposal/audit.md),
[machine-readable audit](outputs/rl/step1-p01-placements-v1-proposal/audit.json),
and separate [feasibility witnesses](outputs/rl/step1-p01-placements-v1-proposal/witnesses.json)
are generated under ignored `outputs/`. The generator and seed reproduce the
suite; the manifest is intentionally not declared frozen or consumed by a
training environment yet. A pre-exclusion proposal is preserved separately as
`outputs/rl/step1-p01-placements-v1-proposal-pre-exclusion/` and must not be
used. The current digest above is the one to review.

| Split | Layouts | Distance 2 / 3 / 4+ | Direction sectors 0–5 | City interior / edge / corner | Edge starts north / south / west / east |
| --- | ---: | --- | --- | --- | --- |
| Train | 384 | 128 / 128 / 128 | 77 / 48 / 72 / 69 / 57 / 61 | 118 / 197 / 69 | 5 / 6 / 7 / 3 |
| Validation | 96 | 32 / 32 / 32 | 21 / 12 / 21 / 17 / 9 / 16 | 34 / 45 / 17 | 3 / 3 / 3 / 3 |
| Final | 192 | 64 / 64 / 64 | 36 / 24 / 38 / 40 / 20 / 34 | 61 / 104 / 27 | 3 / 3 / 3 / 3 |

Every split and distance stratum includes all six direction sectors, all
three city-location classes, and all four edge starts. Train and final use
all 36 possible city coordinates; validation uses 34. Distance is the minimum
engine hex distance from any attacker to the city. Direction is the angle from
the city center to the three-attacker centroid in the engine's hex-center
geometry: sector 0 starts due east, sectors increase counterclockwise in
half-open 60° bins, and an exact boundary belongs to the next sector. An edge
start means all three attackers share that boundary row or column; all matching
edges are recorded.

The generator enumerated 1,644 compact formations and 39,089 eligible joint
placements after explicitly excluding the canonical opening and its identical-
warrior swap. It attempted 672 candidate witnesses and admitted all 672.
Each witness was independently replayed through `Game` and ended in melee
city capture between turns 7 and 11 (mean 8.41), using 16–29 actions (mean
20.64), well inside the unchanged turn-20 deadline. Unattempted candidates
have **not** been proved feasible. Controller failure would mean unverified,
not unwinnable; admission is conditioned on actual controller success.

The controller's bounded joint-position search routes a slinger and at least
one warrior next to the city, then uses legal slinger attacks and a surviving
warrior for final capture. Witness actions live outside the suite manifest and
must never become training observations or demonstrations. Layout IDs and
split checks canonicalize the two identical warriors; the loader recomputes
identity, geometry tags, quotas, coverage, and content digest, and rejects
cross-split overlap or tampering. The original benchmark scenario is unchanged.

## Validation and limits

- Focused P01 tests: 9 passed; full RL-enabled suite: 236 passed; Ruff lint and
  format checks passed; `git diff --check` passed.
- A fresh-process default generation reproduced the digest above. The saved
  manifest loaded cleanly, and all 672 separate witness action sequences were
  re-applied to fresh engine games and matched their replay digests.
- No placement policy has been trained or evaluated. These witnesses establish
  solvability for this proposed finite suite, **not** that RL will learn it.
- The suite is balanced by distance, not by direction or city location.
  Validation has only 9 layouts in sector 4; validation/final have 3 layouts
  per boundary edge start, one per distance stratum. Edge-specific estimates
  will therefore be noisy. Distinct joint layouts can share city coordinates
  and formations across splits, as the plan permits; this is not a test of
  entirely unseen coordinates or map sizes.

Reproduce into a **new** output directory (the current one is intentionally
non-overwritable):

```sh
uv run --locked --group rl python -m rl.placement_suite --seed 20261013 --output outputs/rl/<new-proposal-directory>
```

The review decision is whether to accept this digest and its deliberately
distance-balanced but uneven directional/edge coverage for P02, or revise
coverage quotas/generator seed first. P02 would then add environment sampling
and contracts against the accepted suite. Do not use the reserved placement
final split for model selection or begin substantial training before the
later P05/P06 review gates.
