# Defended city implementation plan

## Goal and scope

Extend the current city-capture task to one active defender unit protecting one city. The attacker still wins by capturing the city. Begin with one defending **warrior**; introduce one defending **archer** only after the warrior experiments meet the agreed success and retention criteria. The defender starts at **hex distance exactly 2** from its city. Each episode samples one of three scripted defender policies uniformly, using the scenario seed, and keeps that policy for the entire episode.

Keep the engine independent of Gymnasium, rendering, and training code. Preserve the existing passive, wall-less city scenario and its evaluation bank as a regression case. Use plains maps for this milestone; terrain variation and other combat modifiers remain separate roadmap work.

The work is divided into two phases. Finish and validate the engine contract before changing the learning interface or starting defended-city training.

## Phase 1 — Engine improvements

### D01. Freeze the combat and turn contract

Frozen rules, incorporating the user's decisions:

- A living defender may enter and occupy its own active city tile. While garrisoned, only the city can be attacked: the attacker cannot choose the unit as a target, and city attacks do not damage it. The unit becomes targetable normally after leaving the city. No second unit may occupy the tile. Hostile overlaps with active cities remain illegal; after capture, the attacking unit occupies the inactive city as before.
- Effective city defense strength is `max(base city strength, living friendly garrison's melee strength)`. It is recomputed from the current occupancy for each attack; moving or killing the garrison removes the effect immediately. This is a replacement floor, not an additive bonus. With the current defaults (city 25, warrior 20, archer 15), neither initial defender type raises city strength; stronger future units or different base strengths can.
- A surviving melee attacker with capture capability captures when its city attack leaves city HP at zero, even if a garrison is alive. Capture destroys that garrison, then places the attacker on the city and ends the game immediately. If simultaneous city retaliation kills the attacker, the zero-HP city remains uncaptured and the garrison survives. A ranged attack can reduce city HP to zero but never captures or moves onto the city; a later eligible melee attack can capture before city healing. A zero-HP active city still retaliates and heals normally at the end of the defender phase.
- Each side can interleave legal actions across its units. Moving spends the quoted movement cost; an attack requires at least one movement point, can occur once per unit per turn, and consumes the rest of that unit's movement. Melee attacks exchange simultaneous damage using each target's defensive strength; ranged attacks take no retaliation. An attacker `EndTurn` activates a living defender for a normal sequence ending in defender `EndTurn`; if no defender survives, the existing passive transition occurs. Idle units heal at the end of their own phase. The defender city heals after the defender phase, then the turn advances or the turn limit ends the game. Terminal capture or loss of all attackers interrupts the phase immediately. The original passive-city timing and outcomes remain unchanged.
- Archer attacks at hex distance 1 or 2 are always ranged, use ranged strength and the existing line-of-sight rule, and never capture a city. When an archer is attacked, its defensive strength is its melee strength. The same ranged-only attack rule applies to other ranged unit types.

### D02. Symmetric unit combat and legal-action discovery

Extend the core action and combat path so either active player can discover and apply legal unit-target attacks as well as city-target attacks. Include melee warrior attacks and archer range-2 attacks, movement and action-point checks, line of sight, retaliation, death/removal, and terminal checks. Make target identity explicit: a garrisoned unit is excluded from unit-target candidates while its city remains targetable, and the unit becomes targetable after it moves out. Keep damage computation and outcomes deterministic under fixed state/actions. Invalid actions must leave state unchanged.

Update movement and state validation for friendly garrisons without permitting hostile overlap or multiple units on a tile. Review capture, city healing, turn-end healing, and `ATTACKERS_DESTROYED` when the last attacker dies during the defender phase. The existing archer unit statistics provide a starting point; this ticket is about making its range-2 **unit attacks** actually legal and executable.

### D03. Defender turns and scripted-policy driver

Make the engine capable of activating the defender and applying its legal actions through the same `Game.apply` boundary used by the attacker. The script should live outside the simulation core: it queries legal actions and sends typed actions; it must not mutate game state directly. An attacker `EndTurn` hands control to the defender; the scripted driver acts until defender `EndTurn` or a terminal outcome; then the next attacker turn begins. Set a finite action/decision guard so a policy cannot loop indefinitely.

Sample and record the defender policy once per episode. All target ties use **lowest current HP**, then a stable unit identifier. Use seeded, deterministic tie-breaking for equal-distance movement paths and record the seed, selected policy, and applied actions for replay.

| Policy | Behavior |
| --- | --- |
| Aggressive | If an attack is legal, attack the lowest-HP enemy. Otherwise move along a legal path toward the nearest enemy unit; use a stable tie-break for equally near enemies. |
| Defensive | Move toward and enter the city to garrison it. Once garrisoned, attack only enemy units adjacent to the **city** whose current HP is strictly lower than the defender's current HP; among eligible targets, attack the lowest-HP unit. Otherwise hold position. |
| Passive | Stay on the starting tile. Attack the lowest-HP enemy unit adjacent to the **city** when that target is also within the defender's legal attack range and line of sight. Otherwise end the turn. |

The city-adjacency restriction is about the target's position, not the defender's. The defender must still satisfy normal attack legality. For a blocked garrison route, the defensive policy should take the best legal step toward the city and retry on later turns; if no progress is legal, it ends the turn. The policy must never invent an illegal move or attack.

### D04. Defended scenario generation and engine validation

Add a versioned defended-city scenario specification with one city, one defender, and 3–6 attackers. Select a passable, vacant defender start at exactly two hexes from the city. Reject or resample maps that cannot satisfy placement and reachability constraints. Vary start direction so the policy cannot rely on a fixed approach; retain reproducible seeds and explicit scenario IDs. Start with warrior scenarios, and add archer scenarios behind the warrior-stage gate.

For the plains-only Phase 1 generator, reachability means a static defender route to the city and at least one attacker route to a city-adjacent tile with current occupied tiles excluded. It does not certify a win against every defender policy. Archer generation requires an explicit opt-in for engine tests; that opt-in does not itself satisfy the later warrior-training gate.

Add focused tests for unit attack discovery and application, archer range and line of sight, defender turns, garrison entry/exit/death and effective-strength removal, the prohibition on directly targeting or damaging a garrison before capture, capture with a living garrison, zero-HP edge cases, deterministic scripts, and unchanged state after invalid actions. Run the old passive-city tests and a set of old scenario replays to check that the original contract remains intact. For each code ticket run focused tests, the full suite, `uv run --locked ruff check .`, and `uv run --locked ruff format --check .`; record validation and decisions in `planning_docs/IMPLEMENTATION_PROGRESS.md`.

**Phase 1 exit:** a seeded engine-only replay can play every defender policy, with warrior and archer unit combat/garrison behavior covered by tests. The RL environment does not yet need to expose those scenarios.

## Phase 2 — Model improvements and training

### D05. Extend the attacker-only RL interface

Keep the learned policy on the attacker side. After an attacker ends its turn, the environment should execute the entire scripted defender phase before returning the next attacker observation, reward, and termination state. Include defender actions and damage in episode traces and diagnostics. Ensure the PPO transition spans exactly this attacker decision to next attacker decision, including any defender-phase termination.

Extend candidate-action generation, identifiers, descriptors, masks, and rollout storage for attacks against units, while preserving city attacks and stable candidate identity. The entity observation should expose defender unit position, type, HP, and action-relevant state; city occupancy/garrison status and effective defense; and any turn/objective fields the policy needs. Check token and candidate capacities against the largest planned map and six attackers, rather than assuming the current action count. Version the observation/action contracts and test candidate reconstruction from saved PPO rollouts.

### D06. Checkpoint continuation and reward contract

Provide an explicit migration path from selected EA08 entity-attention checkpoints. If new features fit existing reserved fields, verify identical tensor shapes and a true optimizer-state resume. If feature dimensions change, provide a documented weight-transfer adapter, initialize only new parameters, and treat the run as a new optimizer lineage. In both cases audit the parent checkpoint hash, model weights, optimizer handling, observation/action schema, reward version, random seeds, and training-step counters. Do not label weight transfer as an exact resume.

Begin with the current city-capture reward and terminal objective. Measure whether unit damage, attacker losses, or garrison stalemates require shaping. If they do, add a separately versioned reward function and explicit checkpoint transition; avoid a reward that favors farming defender damage over capture. Preserve the ability to train and evaluate earlier non-defended maps under their existing reward contract.

### D07. Defended training and regression suites

Generate new, seeded random-placement defended maps with varied city and attacker starts, rectangular shapes and sizes supported by the entity model, and **3–6 attacker units**. Defender start remains exactly two hexes from the city. Balance the three scripts in training and report each separately. Split train/validation/test by scenario seeds and layouts; hold out combinations of map shape, attacker count, start geometry, and policy seed so validation does not merely repeat training configurations. Check generated maps for feasible movement and capture, including the garrison rule.

Maintain a non-defended open-map **training regression suite** alongside defended scenarios, including the established EA08 variable-map cases and canonical city-capture cases. Start from an explicit mixture such as 75% defended and 25% non-defended episodes, then adjust only from measured retention and defended performance. Keep locked evaluation banks for both families, with results stratified by map size/shape, attacker count, defender policy, and defender unit type. Preserve the older 115-action baseline as a historical reference where its scenario contract applies; the entity model is the defended-city training path.

### D08. Warrior pilot, gate, then archer expansion

Train multiple seeds against the single-warrior defender mixture, continuing from eligible checkpoints. Evaluate at fixed intervals without choosing checkpoints from the locked test bank. Before long runs, freeze numerical gates for capture rate on **each** scripted policy, held-out maps, and non-defended retention, plus the episode/step budget; aggregate performance alone cannot hide a failure against one script. Inspect failures for loops, suicidal attacks, garrison stalemates, and map-specific shortcuts. Select checkpoints using validation, then run the locked test and regression banks once per finalized candidate.

Only after the warrior gate passes, introduce single-archer defender scenarios. Keep some warrior and non-defended episodes in the training mixture, verify that range-2 attacks and line of sight appear in actual traces, and evaluate archer, warrior, and non-defended strata separately. Any reward or schema change gets a new version and a documented checkpoint transition. Record each completed ticket, run configuration, checkpoint lineage, validation result, and remaining blocker in `planning_docs/IMPLEMENTATION_PROGRESS.md`.

**Phase 2 exit:** a reproducible, selected entity-attention checkpoint meets the predeclared defended-warrior gates, retains performance on non-defended maps, and has a documented continuation path. Archer performance is a subsequent gated result, not a prerequisite for calling the warrior milestone complete.

## Phase 3 — City-attack reward and tactical curriculum

These tickets follow the warrior pilot. Continue from a selected, audited checkpoint and use the existing defended and non-defended validation cases for comparisons. Introduce each reward change under a new version with recorded coefficients and checkpoint lineage. Keep the city-capture objective and current engine combat rules; archer expansion and model-controlled defenders remain separate work.

### D09. Shape progress toward an enemy city

Extend the existing potential with a small, bounded distance-to-city term for **each initially controlled attacker unit**. Use distance to a legal attack position, rather than the city tile itself; account for impassable terrain and movement costs when measuring distance. Normalize by the initial roster size so a unit's death cannot improve the score by removing a distant unit from an average. Define behavior for dead units, unreachable positions, already-adjacent units, and terminal states. Apply only the potential difference `gamma * Phi(after) - Phi(before)`; do not pay a recurring proximity bonus for remaining in place.

Resolve the multiple-enemy-city case explicitly before implementation. The current `ScenarioSpec` permits exactly one city, so cover multiple cities in the potential's design and focused state-level checks without silently expanding playable scenarios. A future multi-city scenario must say whether one city is the designated capture objective or whether capturing **any** enemy city wins. For a designated objective, measure distance to that city. For an any-city objective, specify a bounded aggregation over eligible active enemy cities (a maximum of per-city approach progress is the starting proposal); do not sum unnormalized bonuses across cities or assume city ID zero. The potential's target semantics must match the terminal objective, including when a city is captured or becomes unavailable. Do not change win conditions as a side effect of shaping.

Acceptance: version and document the reward contract; show deterministic distance and reward calculations for one city, two cities, blocked routes, a retreat followed by re-approach, and a unit death. Verify discount-matched potential telescoping with zero terminal potential, no profitable movement loop, unchanged city-capture terminal scores, and compatible observations/checkpoint continuation. Compare a bounded continuation against the pre-change selected checkpoint on the same defended and non-defended validation cases, reporting capture, turn/action counts, and wandering/idle failures by defender policy. Review before adopting a coefficient or running a longer training experiment.

### D10. Reward friendly survival and enemy unit destruction

Design a separately versioned reward extension for the **attack objective: capture the enemy city**. Compare a bounded friendly-health/survival potential with a small terminal adjustment for surviving friendly units and destroyed enemy units. Specify how units that begin wounded, reinforcements, garrisons destroyed on capture, and different unit types are counted; normalize against the episode's initial rosters and avoid paying repeatedly for damage that can heal. The city-capture score and earlier-turn preference must remain primary: bound the secondary terms and audit all terminal outcomes so an attractive exchange or prolonged survival cannot score better than a capture. Permit a necessary sacrifice when it leads to a win.

Acceptance: freeze coefficients only after showing reward breakdowns for capture with and without casualties, killing a defender then timing out, waiting to heal, a mutual kill, and losing all attackers. Verify no reward farming from repeated damage/healing or delaying victory, no double count when capture destroys a garrison, and correct handling of defender actions hidden inside attacker transitions. Keep D09 and D10 ablations separate, then compare their combination with the prior selected checkpoint using the same fixed evaluation cases and per-policy metrics. Record reward version, optimizer/checkpoint transition, and any observation change; retain the earlier reward preset for reproducible historical evaluations.

### D11. Build a reusable library of city-attack tactical scenarios

Create a small, versioned library of short attacker-side **city-capture** situations, with hand-authored templates and seeded training variations. Start with (a) a damaged city that an eligible melee attack can capture immediately, (b) wounded attackers for whom ending a turn to heal enables a later capture, and (c) situations requiring attacks to be concentrated on the defender or city instead of being split ineffectively. The current static `ScenarioSpec` always starts units and cities at full HP; support damaged openings through versioned scenario setup fields or a verified engine replay prefix, with deterministic reset, serialization, and state validation. Vary HP, unit positions, action availability, defender behavior, and supported board geometry within the engine's legal state rules. Record each scenario's intended lesson, initial state, seed, and objective; use the current engine and defender scripts without adding new combat rules or a separate elimination objective.

Keep a compact fixed diagnostic set distinct from randomized training instances. For curated templates, verify a winning continuation with an engine replay or a bounded exact search where feasible; generated variants that lack such a witness must be labeled unverified rather than assumed winnable. Include immediate-win checks that an optimal capture action is available, and healing/concentration checks with a demonstrable successful sequence. Establish baseline results for each tactic and for the existing full-episode defended, EA08, and canonical cases. Prevent fixed diagnostic instances from entering training. The library should be reusable by later policy architectures and future two-sided training, while this ticket keeps the present city-attack objective.

### D12. Train on tactical scenarios and the D08 scenario mixture

Continue an audited selected D08 entity-attention checkpoint using the reward contract selected from D09–D10 and the training scenarios from D11. Start with a documented mixture of 80% existing D08 training episodes (retaining its defended/EA08/canonical proportions) and 20% randomized tactical episodes; adjust the mix only in response to measured tactical learning and full-episode retention. Keep the fixed D11 diagnostics and D08 validation cases out of training. Record the parent checkpoint, reward version and coefficients, suite digests, mixture, seeds, action budget, and any optimizer-state transition. Run a short transfer smoke and inspect its rewards, action legality, and checkpoint reload before a longer bounded training run.

Acceptance: evaluate at fixed intervals on each held-out tactical family and on the unchanged D08 validation bank, reporting immediate captures, healing decisions, attack concentration, city capture by defender policy, EA08/canonical retention, turns, actions, casualties, and failure modes. Select checkpoints using predeclared validation criteria that require full-episode capture and retention as well as tactical improvement; do not select on the locked D08 test bank. Compare the selected result with the pre-D09 D08 checkpoint on identical evaluation cases, including deterministic and stochastic play. Verify representative success and failure replays, document whether the new reward and drills helped, and open the locked test bank only for a finalized candidate under the existing D08 protocol. Do not advance to archer or two-sided training as part of this ticket.
