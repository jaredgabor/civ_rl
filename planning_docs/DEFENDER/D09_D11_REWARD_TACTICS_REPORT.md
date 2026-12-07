# D09–D11 reward and tactical-scenario handoff

Implemented 2026-10-22. These are experimental reward presets and a diagnostic
library, not a claim that the new rewards improve the trained policy. D12 is
the separate tactical-mixture training ticket.

## Reward contract

The historical `turn-damage-v2` preset remains available. The new named
presets are `turn-distance-v1` (D09 only), `turn-units-v1` (D10 only), and
`turn-tactics-v1` (both). Their resolved parameter manifests identify reward
contract versions 4, 4, and 5, respectively. No observation/action tensor or
network parameter shape changed; the old selected D08 checkpoint loads with
weights and optimizer state intact. The global entity-interface reward field
remains 3 because it denotes that earlier shape-preserving interface upgrade;
the named preset and resolved parameters distinguish the new rewards.

The D09 potential adds `0.10 × mean(4/(4+d))`, where `d` is shortest static
terrain/movement-point cost from each living attacker to a passable tile
adjacent to an active enemy city. Dead initial-roster slots contribute zero.
Adjacent units score one, unreachable units zero. Mountains and other cities
block routes; woods, hills, and rivers affect cost. Temporary unit occupancy
and within-turn movement-point availability are intentionally ignored by this
static guide. A designated objective can be passed by city ID. Otherwise each
unit takes its best active enemy city; city damage likewise takes the maximum,
not the sum. The playable scenarios still have one defender city. The engine
does not yet support an any-city win condition for multi-city scenarios.
Only `gamma × Phi(after) − Phi(before)` is paid; terminal potential is zero.
For the canonical snapshot, the mean approach score is 0.800000 (D09
contribution 0.080000). Moving warrior 0 to `(3, 2)` raises it to 0.866667,
so that step's distance shaping is `0.99 × 0.086667 − 0.080000 = 0.005800`.
Moving back yields −0.007467; the two-step discounted loop returns
−0.001592. If that warrior dies, the three-slot score is 0.533333 rather
than an artificially improved two-unit average. Adding a second active city
at `(0, 0)` leaves the any-city score 0.800000; selecting that city alone
gives 0.634921. On a separate valid 5×5 board with attacker `(0, 0)` and city
`(4, 4)`, the score is 0.444444 on plains and zero when a full mountain row
cuts off the route.

D10 adds `0.04 × mean(friendly HP/max HP)` and `0.04 × fraction of initial
defenders destroyed` to the potential. It adds at most `0.01` for friendly
survival and `0.01` for enemy destruction to terminal score. Counts are per
unit, not weighted by kind or strength. Units that start wounded use their
actual initial HP and can earn shaping by healing. Current engine rosters are
fixed and dead unit records persist; reward transitions reject roster changes
until reinforcement semantics are explicitly implemented. A garrison
destroyed on city capture is one defender loss. Secondary terminal bonuses
are ≤0.02, smaller than the 0.03 bonus for capturing one turn earlier, and
cannot turn a loss into a win. A necessary sacrifice remains preferable when
it secures capture. There is no recurring kill, heal, or proximity payment.

Illustrative undiscounted terminal scores with three attackers, one defender,
turn limit 20, capture on turn 10, and timeout city HP 20/100:

| Outcome | Score |
| --- | ---: |
| Capture, three survivors, defender destroyed | 1.320000 |
| Capture, two survivors, defender destroyed | 1.316667 |
| Timeout, three survivors, defender destroyed | −0.780000 |
| Timeout, two survivors, defender destroyed | −0.783333 |
| All attackers destroyed, defender alive | −1.000000 |

Healing an attacker from 40 to 100 HP while the other two are healthy raises
the health potential from 0.032 to 0.040; repeating damage/heal cannot farm
discounted shaping. A garrison destroyed by capture earns the 0.01 defender
terminal adjustment once, not an extra city-and-unit payment. Actual terminal
task rewards use the existing discount compensation to preserve this ranking
under `gamma=0.99`.

Focused tests cover multi-city routing, blocked routes, dead units, terminal
zero potential, discount-matched telescoping and unprofitable healing/movement
cycles, five terminal-outcome breakdowns, fixed rosters, injured scenario
serialization, and rewards across a hidden scripted-defender phase.

## Bounded D09/D10 ablations

Each ablation loaded the same audited seed-0 D08 selected checkpoint
(`218e9776…6cb84262b1f01e10d8cd2e6`), kept its optimizer, trained only
1,024 attacker decisions on MPS, and used the unchanged 70-case D08 validation
bank (`2b2a340e…`). Modes below are deterministic/stochastic captures; defended
has 12 cases per mode, EA08 has 22, canonical has one.

| Policy | Defended | EA08 | Canonical |
| --- | --- | --- | --- |
| D08 parent | 9/9 | 22/22 | 1/1 |
| D09 distance | 8/8 | 21/21 | 1/1 |
| D10 units | 10/6 | 21/21 | 1/1 |
| D09+D10 combined | 9/9 | 22/22 | 1/1 |

The combined result retains the parent aggregate but changes which defender
policies fail: aggressive 3/4, defensive 2/2, passive 4/3, versus parent
3/3 for each (four cases per mode). Deterministic defended capture turns and
actions: parent 4.11/23.56, D09 3.38/25.13, D10 3.60/24.20, combined
4.11/26.00. No invalid requests occurred. End-of-episode full-city-HP
failures were parent 1/2, D09 2/1, D10 1/1, combined 2/1; this is a
no-damage-at-end proxy, **not** a direct measurement of wandering or idling,
because city healing can also restore HP. Inspect replays before diagnosing
such cases. One rollout is far too small to choose coefficients by learning
outcome. Do not promote the combined preset to a long run solely on this test.

Artifacts are ignored under `outputs/rl/d09-ablation-seed0-20261022/`,
`d10-ablation-seed0-20261022/`, and
`d09d10-combined-seed0-20261022/`. Each includes the checkpoint, resolved
reward parameters, parent/optimizer identity, suite digests, and per-case
validation report. `rl.reward_ablation` reproduces this bounded comparison.
MPS needs device access outside the task sandbox; the production trainers and
parallel-seed launcher already support device selection. S05 found two CPU
seeds beneficial, but simultaneous MPS trainers remain unbenchmarked for
unified-memory pressure. For D12, start with two concurrent CPU seeds or one
MPS seed at a time, then test two concurrent MPS seeds only with a short
memory/throughput smoke.

## D11 tactical library and baseline

`rl.tactical_scenarios` generated 24 seeded training cases and four fixed
validation diagnostics, one each for immediate capture, waiting to heal,
concentrating on the city, and eliminating a defender before siege. Every
case has an engine-verified capture witness and replay digest. Training uses
6×7, 7×6, and 8×8 boards; the fixed diagnostics use 7×7 and a distinct city
center. Train reset cannot select a diagnostic ID. Scenario version 2 adds
optional starting HP to units/cities;
v1 serialization remains unchanged. `TacticalEnv` exposes the normal entity
observation/candidate/mask interface without changing the engine. The saved
suite v2 digest is `49c877fe…a6102dc` at
`outputs/rl/d11-tactical-suite-v2-20261022.json`. The earlier suite v1 remains
readable, but v2 is the handoff suite.

On the fixed diagnostics, seed-0 D08 selected captures immediate city and
city-concentration in both modes, but loses heal and defender-concentration
in both. Seed 1 captures only immediate city in both modes. These are one
case per tactic per mode, so they identify failure examples rather than
estimating generalization. Full-episode parent D08 validation: seed 0 defended
9/9, EA08 22/22, canonical 1/1; seed 1 defended 10/6, EA08 22/21,
canonical 1/1. The `rl.tactical_evaluate` utility evaluates the fixed
diagnostics and records the first action, outcome, turn, action count,
remaining city HP, and surviving units. Its ignored baseline reports are
`outputs/rl/d11-tactical-v2-seed{0,1}-baseline-20261022.json`.

Example regeneration (choose a fresh output path):

```sh
uv run --locked python -m rl.tactical_scenarios \
  --output outputs/rl/my-tactical-suite.json --seed 20261022
```

Next: D12 should first choose and freeze a reward preset, attach the 20%
tactical/80% D08 training mixture, and assess two independent seeds against
these unchanged diagnostics and the full D08 validation bank. No D12 training
was started here. The locked D08 test bank remains unopened.
