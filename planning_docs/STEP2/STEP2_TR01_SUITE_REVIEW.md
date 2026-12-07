# Step 2 TR01 terrain-suite review

Status: implementation complete; suite acceptance required before TR02.

TR01 adds the `terrain-siege-v1` family, a deterministic suite generator,
turn-aware route-impact checks, a terrain-aware joint feasibility controller,
strict suite/witness loading, and deterministic representative review
artifacts. It does not change the engine, RL observation, environment, reward,
or training code.

## Proposed suite

| Contract | Value |
| --- | --- |
| Terrain suite digest | `96e27dd1e4867ef2c1002da4207bac51395da80959ccb0f1044e003c6013a271` |
| Step 1 parent digest | `7202ad769defe1cec856b88df3ae6d365f40082000351253521dbf0ecc71f098` |
| Generator seed/version | `20261014` / `1` |
| Controller version | `1` |
| Output | `outputs/rl/step2-tr01-terrain-v1-proposal/` |

The suite contains 336 layouts: 192 train, 48 validation, and 96 final. Every
split is exactly balanced across the four terrain profiles and the three Step 1
starting-distance strata.

| Split | Hills / mountains / rivers / mixed | Distance 2 / 3 / 4+ |
| --- | --- | --- |
| Train | 48 / 48 / 48 / 48 | 64 / 64 / 64 |
| Validation | 12 / 12 / 12 / 12 | 16 / 16 / 16 |
| Final | 24 / 24 / 24 / 24 | 32 / 32 / 32 |

Within every profile/split pair, distance strata are also equal: 16 each for
train, 4 each for validation, and 8 each for final.

The generator used 304 distinct Step 1 base placements; no base is reused more
than twice. All 336 static terrain/river patterns are distinct, and no complete
scenario or warrior-swapped equivalent crosses splits.

## Mechanical relevance and feasibility

Starting units and cities are always on plains. Rivers join passable land, the
city retains at least two passable attack tiles, and every attacker has a route
to the city.

A layout is rejected unless each mechanic named by its profile changes at
least one attacker's minimum Move/EndTurn approach cost under the real
2-movement rules. Thus a mixed layout must demonstrate a measurable hill,
mountain, and river effect independently; terrain cannot be admitted merely as
background decoration.

The generator considered 1,496 candidates, admitting 336 and rejecting 1,160:

| Rejection | Count |
| --- | ---: |
| Mixed mechanic was decorative | 605 |
| River was decorative | 188 |
| Candidate map construction failed | 124 |
| Hill was decorative | 118 |
| Mountain was decorative | 93 |
| City had fewer than two passable attack tiles | 30 |
| Bounded joint route exceeded 200,000 expansions | 2 |

These rejections are generator/controller limits, not evidence that a rejected
map is objectively unwinnable.

Every admitted layout was then played through the public `Game` API. The
controller jointly routes units with real hill costs, mountain passability,
river crossings, occupancy, movement reset, and `EndTurn`. It uses the slinger
to reduce the city safely and a warrior for the required melee capture.

All 336 saved witnesses replayed successfully in a fresh process. Witnesses
capture between turns 7 and 11 (mean 8.78) and use 16–30 actions (mean 21.52).
Collectively they enter hills 252 times and cross rivers 181 times. Witnesses
are verification artifacts only and must never be supplied to training.

## Geometry coverage and limitations

The terrain/profile and distance balances are exact. Direction and city
location inherit the finite Step 1 split and are only approximately balanced:

| Split | Direction sectors 0–5 | City interior / edge / corner |
| --- | --- | --- |
| Train | 34 / 30 / 33 / 33 / 29 / 33 | 59 / 99 / 34 |
| Validation | 9 / 5 / 10 / 9 / 6 / 9 | 16 / 24 / 8 |
| Final | 18 / 17 / 18 / 17 / 9 / 17 | 30 / 51 / 15 |

Full-edge attacker formations remain rare: train has north/south/west/east
counts 5/2/3/2, validation 2/3/2/1, and final 0/2/1/2. The final suite therefore
does not support a separate claim about north-edge starts. This is acceptable
for the proposed Step 2 milestone because terrain profiles and distances are
the prespecified strata, while direction, city location, and edge starts are
reported diagnostic tags. Expanding those small cells would require a larger
suite or relaxing the accepted Step 1 parent splits.

The witness is deliberately conservative, not an optimal policy. Its turn
counts prove feasibility within the unchanged deadline but do not define the
performance expected from RL.

## Representative review artifacts

The ignored `review/` directory contains the deterministic shortest and longest
**training-split** witness for every profile. Validation and final layouts are
not used for presentation. Each representative has an opening PNG, capture PNG,
and self-contained verified replay:

- `hills-short` and `hills-long`
- `mountains-short` and `mountains-long`
- `rivers-short` and `rivers-long`
- `mixed-short` and `mixed-long`

All sixteen PNGs were generated, and the eight openings plus the four longest
capture frames were visually inspected. Hills, mountains, and canonical river
edges render correctly; start tiles are plains; cities retain approaches; and
the final frames show melee occupation of the captured city.

## Reproduce and verify

```sh
uv run --locked --group rl python -m rl.terrain_suite \
  --placement-suite outputs/rl/step1-p01-placements-v1-proposal/suite.json \
  --output outputs/rl/<new-terrain-proposal> \
  --seed 20261014 \
  --render-review
```

A separate fresh-process regeneration produced the same suite digest, layout
count, candidate-attempt count, and rejection count. Independently reload and
replay the saved witnesses with:

```sh
uv run --locked --group rl python -c \
  'from rl.terrain_suite import load_suite, load_and_verify_witnesses; root="outputs/rl/step2-tr01-terrain-v1-proposal"; suite, layouts, _, _ = load_suite(root + "/suite.json", "outputs/rl/step1-p01-placements-v1-proposal/suite.json"); print(load_and_verify_witnesses(root + "/witnesses.json", suite, layouts))'
```

## Review decision

Accepting TR01 freezes the terrain suite digest above for TR02–TR06. The main
tradeoff to review is the geometry distribution: exact terrain/distance
balance and strong base-layout diversity, but small and nonuniform edge-start
cells inherited from Step 1. If that is acceptable, TR02 can implement the
193-value observation and terrain environment contract against this suite.
