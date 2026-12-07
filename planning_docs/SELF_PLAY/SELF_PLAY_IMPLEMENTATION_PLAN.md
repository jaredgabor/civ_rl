# Progression to self-play

Status: Section 11 choices and the mutually lethal target-survives and unit
fortification rules approved by the user, 2026-10-25. Flanking/support remains
deferred. This document authorizes no training runs.

## 1. Goal and scope

Develop one objective-conditioned team policy that controls every unit on its
side, chooses actions in any order, and can play either side of varied small
combat games. Start from each seed's existing entity-attention weights, learn
against several scripted opponents, then train against frozen policy opponents.
The tactical library remains useful for diagnostics and occasional practice;
perfect performance on its four families is not a prerequisite for this work.

Use two independent learner lineages, seeds 0 and 1. Begin with warriors and
open terrain. Extend to unequal forces, survival, city defense, two-city capture,
and terrain in stages. Keep current combat, movement, healing, and garrison
mechanics unless a change is explicitly approved. Walls, production, fog of war,
new combat modifiers, and a human interface are outside this milestone.

All numerical settings below are proposed experiment defaults, not findings
that these budgets or thresholds will be sufficient.

## 2. Challenges to the outline

1. **The new objectives need precise success and failure rules.** Survival can
   correctly reward retreat or hiding. It needs a finite deadline and an enemy
   tasked with elimination. City defense needs a deadline too; both players
   cannot receive an independent success bonus for waiting indefinitely.
2. **Unequal forces need separate assessments.** A 1-vs-3 elimination start may
   be unwinnable. Requiring high win rates on every such configuration would
   produce an impossible promotion gate. Pair weaker forces with survival where
   appropriate, and report results by role and force ratio.
3. **Too many new modes at once would obscure failures.** Establish 3-vs-3
   elimination first. Add city modes and asymmetry after the interfaces and
   learning signal work. The eventual generator should provide broad variation
   without requiring a library of human-designed tactical solutions.
4. **One older opponent is a useful first experiment, but a poor permanent
   curriculum.** A policy can learn one opponent's weaknesses and forget how to
   beat others. Keep a small history of opponents and some scripts. Historical
   opponent ensembles have been used specifically to reduce this overfitting
   [1]; they do not guarantee convergence or steadily rising skill.
5. **Transfer is an initialization, not proof of general ability.** Existing
   models learned a city-capture role. They have never been trained to eliminate
   all enemies, defend their own city, or act from the other side's perspective.
   Their critic also estimates a different reward function. Warm-up failures do
   not prevent transfer, but their gate must not be described as passed.
6. **Self-play win rate alone is misleading.** Comparable opponents can remain
   near 50% while both improve, or cycle through counters. Measure against fixed
   scripts, historical policies, both side assignments, and held-out layouts.
7. **Scripts must actually exercise the new tasks.** A defender script that only
   attacks adjacent units is inadequate for open-field battles. Opponents must
   navigate, pursue objectives, and eventually engage. Their quality needs a
   small behavioral audit before they become training opponents.

## 3. Starting checkpoints and migration

Seed 1 completed decision warm-up and post-kill warm-up. Its selected post-kill
checkpoint has `needs_review` status: concentrate-defender validation was 10/20
deterministic and 7/20 stochastic against each script, with earlier tactics at
19–20/20. These are the baseline results, not a successful tactical gate.

Seed 0 has now completed decision and post-kill warm-up. Its selected post-kill
checkpoint passed the tactical gate once but ended `needs_review` because two
consecutive passes were required. See `SP01_MATCH_CONTRACT.md` for both parents'
hashes, selected updates, and validation baselines.

Planned parents:

- Seed 0: `outputs/rl/tactical-postkill-warmup/seed0/checkpoints/selected.zip`.
- Seed 1: `outputs/rl/tactical-postkill-warmup/seed1/checkpoints/selected.zip`.

Record each parent's digest, selected update, validation receipt, and original
stage-2 ancestry. Keep the stage-2 parents for a fallback initialization if
transfer materially deteriorates. Do not run a mandatory second baseline arm.

Use an explicit new-task export that accepts a completed warm-up checkpoint
with `needs_review`, records that fact, and checks architecture compatibility.
Do not weaken the existing tactical PPO gate. Copy the encoder and action
scorer; reset the critic head and all optimizer state for the new reward. If
feature dimensions grow, copy existing columns and zero-initialize added input
columns. Version the conversion and verify actor logits on legacy attacker
observations before new training. Semantic changes in features need an explicit
mapping; equal tensor shapes are not evidence of compatibility.

## 4. What the repository already supports, and what must change

Reusable pieces include typed actions, legal-action masks, deterministic
transitions, unit combat and healing, entity attention with variable entities,
MPS training, subprocess environments, checkpointing, and replay rendering.

Current restrictions found during review:

- `engine/scenarios.py`: exactly one city, owned by DEFENDER.
- `engine/legal.py`: only ATTACKER can target enemy cities.
- `engine/game.py`: attacker-specific defeat, asymmetric phase scheduling and
  defender-city healing.
- `engine/combat.py`, `engine/state.py`, `engine/cities.py`: capture immediately
  ends a siege and uses siege-specific city state and validation.
- `rl/entity_observation.py`: objective codes exist, but the encoder requires
  one defender city and always sets CAPTURE_CITY. Several global features use
  absolute attacker/defender counts despite relative entity ownership.
- `rl/entity_env.py`: only the attacker learns; its EndTurn includes the entire
  scripted defender phase.
- `rl/rewards.py`: attacker city-capture rewards, including inverse-discount
  terminal compensation. These cannot simply be applied to the other side.

Introduce a general match specification and objective resolver, while preserving
the old siege contract through a compatibility path. Use one shared match
environment and configurable runner for these new modes, rather than another
environment/trainer pair for each curriculum stage. Keep the engine independent
of Gymnasium, PyTorch, and opponent inference.

## 5. Proposed match rules

One policy controls a whole team. Sequential actions and explicit EndTurn remain;
unit actions can interleave freely. Both teams observe the full state and the
public objectives. Team identity, starting side, and tactical role are separate.

| Match family | Objectives | Terminal result | Initial horizon |
|---|---|---|---|
| Elimination | Both eliminate all enemy units | Side with survivors wins when the other has none; both destroyed is a draw; deadline is a draw | 30 rounds |
| Pursuit/survival | Stronger side eliminates; weaker side survives | Pursuer wins if survivor loses all units; survivor wins at deadline with at least one unit, or earlier if pursuer is eliminated | 12 rounds |
| Siege/defense | One captures designated city; other defends it | Capture wins immediately for attacker; attacker elimination or deadline wins for defender | 30 rounds |
| Two-city capture | Each captures the other team's designated city | First valid capture wins; losing all units also loses; both destroyed or deadline without capture is a draw | 30 rounds |

The two-city mode is a city race: no carried flag, respawning, or recapture
mechanic. A defense side can still win with no units if its city survives.
Capture requires a surviving melee capturer; ranged damage alone cannot win.
An enemy garrison remains untargetable separately and is destroyed on capture.
The general ruleset applies the approved mutually lethal rule: the combat
target survives at 1 HP and the actor dies if both would otherwise die.
The table's mutual-destruction result remains a defensive fallback for any
other event that could remove both final units.

Evaluate objectives after each atomic action and before advancing phases. At a
deadline, finish both sides' scheduled phases and resolve combat/capture before
the deadline result. Define a round as one phase for each side, including empty
phases where a city still defends. Randomize initiative at episode start. Heal
each team's eligible units at its phase end and its active cities once per round
at the agreed round boundary; apply the same schedule to both teams. Document
how this general-mode schedule differs from legacy siege timing.

A 1,000-total-action guard applies to new matches in both training and evaluation,
counting actions by both sides. Treat hitting it as a recorded draw and true
terminal state. Report guard hits separately and investigate any occurrence;
ordinary games should resolve by objectives or round deadline first.

## 6. Observations, transitions, and rewards

### Perspective and objectives

Encode friendly/enemy ownership, live and initial rosters, city counts, objectives,
and target cities relative to the observing team. Include both teams' objective
types, target-city references where relevant, rounds remaining, and initiative.
City-free matches use masked city tokens and an absent objective-city reference.
Do not expose opponent checkpoint IDs or script identity as policy features.
Keep typed action identities reversible to the actual engine owner and unit IDs.

The same model must operate in either seat. Verify owner swaps, ID permutations,
absent cities, and target selection without assuming coordinate reflection is an
exact symmetry of every rectangular hex board.

### Learner transition boundary

Retain MaskablePPO initially. An environment controls one learning team and a
frozen opponent. A learner action advances to its next decision; EndTurn runs
the opponent's phase before returning. Accumulate reward for all intervening
events, including losses during the opponent's phase. Only learner decisions
enter its PPO rollout. If the opponent acts first on reset, run that phase before
the first learner observation; prohibit immediate terminal starts in the initial
generator rather than discard them silently.

Maintain a reward ledger for both teams from the initial state, including that
opening opponent phase. Buffer any reward before the first learner action into
its first transition and include it in episode totals. This makes aggregation
auditable and keeps both teams' shaped episode returns on the same time boundary.

Choose the opponent once per episode. Keep its weights frozen and in inference
mode. The policy receives the correct objective and perspective on each side.

### Initial reward proposal

Use a common scale across objectives:

- Win: +1; loss: -1; draw: 0.
- Decisive wins before the horizon get a bounded turn bonus
  `b = 0.10 * (1 - completed_rounds / horizon)`; winner receives `+(1+b)` and
  loser `-(1+b)`. Deadline survival/defense wins receive +1 and -1 with no bonus.
- No repeated alive bonus, per-action bonus, or direct repeated damage payment.

For bounded shaping, define `H_i` as remaining unit HP divided by that team's
initial maximum HP total, and `L_i` as living units divided by initial unit count.
With fixed initial rosters, for team i and opponent j:

`Phi_i(s) = 0.10 * (H_i - H_j) + 0.10 * (L_i - L_j) + city_term_i(s)`.

The city term is zero in city-free modes; +0.10 times damage fraction on the
enemy objective city minus 0.10 times damage fraction on the friendly objective
city. In single-city siege it is positive for the capturing side and negative
for the defender. The corresponding potential for the other side is its negative.
Set all potentials to zero at terminal states. Reward each learner transition
with terminal payoff, if any, plus `gamma * Phi(next) - Phi(current)`.

Propose **gamma = 1.0 for these finite-horizon matches**, GAE lambda 0.95, and
the explicit turn bonus above. This avoids discounting a team differently merely
because it uses more micro-actions between turns, and avoids the existing
inverse-discount compensation growing over long games. It also makes potential
changes telescope: healing/damage cycles cannot generate additional total
return, and opposing payoffs remain zero-sum even with different action counts.
Tradeoff: undiscounted targets can have higher variance; use the critic, GAE,
short horizons, and measured pilot diagnostics. If gamma below 1 is later needed,
revisit the temporal convention explicitly instead of reintroducing compensation.

These are deliberate hypotheses to test. Terminal success remains the objective;
HP and survival provide intermediate feedback without making a necessary
sacrifice a terminal penalty. Validate reward arithmetic on a handful of scripted
trajectories, including heal loops, mutual destruction, capture, and timeout.

## 7. Scenarios and scripted opponents

Generate training layouts on demand from a versioned configuration and seed.
Persist enough information to replay every failed match. Begin with 6x6–10x10
rectangles, varied aspect ratios, and open terrain. Sample orientations, initiative,
separation, and formations; initially use full HP to avoid an additional difficulty
axis. Add bounded HP variation and terrain after the first elimination pilot.

Progression:

1. 3-vs-3 elimination, with nearby and moderately separated starts.
2. Add 3-vs-2 elimination and 3-vs-1 pursuit/survival, training both roles.
3. Add siege/defense and two-city capture, with cities away from board edges.
4. Add hills, rivers, and mountains using existing Step-2 generation rules/assets
   where practical. Check reachability and exclude disconnected objective areas.

No witness is required for every generated layout. Check legality, connectivity,
nonterminal starts, reachable objectives, roster limits, and candidate capacity.
Do not call a scenario winnable merely because it passes these checks. Record
force ratios and starting distances so difficulty can be analyzed by family.

Use three initial script styles, all applicable to either seat:

- Aggressive: pursue enemies/objective and focus legal attacks on low-HP targets.
- Cautious: prefer healing when injured, with objective-aware pursuit/defense
  and bounded waiting; the existing heal-until-full behavior is a starting point.
- Objective-focused: prioritize the designated city or protect it; in elimination,
  gather units and focus attacks; in survival, retreat when threatened.

Sample styles uniformly per episode initially. Seed tie-breaking. The generic
script API should return one legal action at a time; its bounded driver must
finish the phase. Audit pursuit, retreats, city attacks, healing, and focus fire
on a few cases. Keep one distinct script parameterization out of training for
evaluation. Full optimality or exhaustive witnesses are unnecessary.

Reserve a compact fixed validation bank: 24 layouts per active family, paired
across learner seats and initiative. Report deterministic and stochastic policy
results with fixed evaluation RNG seeds. Use disjoint generator seed streams and
layout fingerprints to keep validation layouts out of training. Generate one
similar-sized fresh test bank at milestone closure, once. Reuse the old tactical
validation maps for diagnostics; do not feed their corrections into training.

## 8. Scripted training protocol

Start each lineage with a 10,240-learner-action integration smoke. For the first
learning pilot, use up to 122,880 learner actions with validation every 12,288.
Initially train 100% elimination. Once it learns engagement, add other families
in short blocks, retaining earlier families. A proposed full mixture is 40%
elimination (3-vs-3 and 3-vs-2), 20% pursuit/survival, 20% siege/defense, and 20%
two-city capture. Sample each asymmetric role equally within its family. These
are episode probabilities; also report actual action shares.

Initial PPO settings: 4 environments, 256 steps/environment, batch size 64,
5 epochs, learning rate 3e-5, clip range 0.1, target KL 0.02, entropy coefficient
0.01, and gradient norm cap 0.5. Confirm rollout rounding in reported budgets.
These conservative starting values are not an established optimum. Log approximate
KL, clip fraction, entropy, explained variance, episode length, draw rate, and
each reward component. Save every evaluated checkpoint, latest, and selected.

Train seeds 0 and 1 as separate processes with MPS and CPU environment workers,
using the SPEEDUP work's measured configuration where applicable. Opponent
inference adds work: profile a short smoke before increasing worker counts or
moving opponent inference to MPS. Avoid copying many policy networks into every
worker; use a bounded resident cache or central batching if measurements justify
it. Record wall time, learner actions/sec, engine actions/sec, and evaluation time
separately. Parallel seeds share the same GPU and are not independent GPU jobs.

Provisional gate for the first self-play pilot: balanced 3-vs-3 match score
(`win + 0.5 * draw`) at least 0.75 against the training script mixture, at least
0.60 against each style and the withheld parameterization, draw rate below 25%,
and no strong persistent seat bias, for two consecutive evaluations. Report counts
and uncertainty; small banks make these operational gates, not statistical proof.
Do not impose the same absolute win rate on the disadvantaged roles. Add their
own script baselines and learning curves before adopting a promotion threshold.

If the first pilot fails, inspect representative trajectories, action masks,
reward timing, and script behavior before increasing the budget. A bounded
self-play elimination pilot can start once this gate passes even if other modes
are still being introduced. Broader self-play includes only validated modes.

## 9. Frozen-opponent self-play

Start with one frozen script-trained policy opponent as an integration check.
Then give each learner an episode-level mixture: 50% latest accepted compatible
policy, 30% uniformly sampled older snapshots, and 20% scripts. Keep at most
eight policy snapshots resident/active, retaining the first competent baseline
and a spread of generations; archive all checkpoint files. Renormalize the
historical bucket when it is initially empty.

Both learners practice both seats and all enabled objectives. Their primary
training pools contain their own histories, so results remain separate runs.
Use seed 0 vs seed 1 as an additional evaluation, and consider cross-seed training
opponents later if useful. Seed numbers alone do not make the two policies diverse.

Freeze a pool manifest for a training block and snapshot all opponent paths and
digests. At a promotion boundary, finish existing matches under their old
opponents; new episodes can use the new pool. Never change an opponent's weights
mid-episode or put its actions into the learner's rollout. Retain normal on-policy
PPO collection; historical opponents do not imply replaying stale PPO transitions.

Begin with one 49,152-action self-play block per seed, evaluate every 12,288, then
review. If sound, allow blocks up to 245,760 learner actions or a 3-hour wall-time
cap, whichever comes first, with clean checkpoints on interruption. Resuming must
restore RNGs, opponent pool version, optimizer/config, and counters or explicitly
mark a new continuation if exact episode resumption is unsupported.

Promotion uses a fixed validation schedule against scripts, the previous accepted
policy, and older anchors. Candidate should score at least 0.55 against the prior
policy and lose no more than 0.10 match score against fixed script/anchor averages
for two checks; report per-family/role results so aggregation cannot hide a collapse.
These provisional thresholds may be revised after pilot variance is measured.
If no checkpoint passes, retain the incumbent and review evidence at the block
cap. Do not equate failure to promote with proof that nothing was learned.

Save an opponent-by-checkpoint payoff matrix, including draws and seat splits.
Use match scores as the primary evidence; Elo alone would conceal matchup cycles.

## 10. Implementation tickets, in dependency order

| Ticket | Work and acceptance criteria |
|---|---|
| SP01 — Contract and parents | Resolve the review choices below; record completed seed parents and baseline reports; define match/objective/result schemas, horizons, timing, reward formula, and checkpoint conversion. Implementation can begin while seed 0 finishes, but its export waits for completion. |
| SP02 — General engine matches | Support zero/one/two cities, symmetric phases, city targeting by either team, all four objective pairings, and explicit winner/draw/reason. Preserve legacy siege results. Check atomic invalid actions, mutual deaths, city capture/garrison, deadline ordering, healing counts, and empty-team phases. |
| SP03 — Perspective and transfer | Implement relative observations, both objectives/targets, absent cities, reversible action keys, and versioned checkpoint export. Verify mapped legacy actor outputs and symmetric owner behavior. Preserve encoder/scorer; reset critic and optimizer. |
| SP04 — Match environment and rewards | Implement learning-side wrapper, opponent driver interface, objective rewards/potentials, and learner transition accounting. Verify terminal events during opponent turns, reset initiative, action guard, potential telescoping, zero-sum payoffs, and replay identity. |
| SP05 — Generator and scripts | Add reproducible procedural training layouts and compact validation bank; implement/audit three scripts for both roles. Store generator configs under `training_resources/general_combat/`. Include map previews and a few example replays; no exhaustive witness generation. |
| SP06 — Runner and scripted pilot setup | One configurable runner/evaluator for all modes, MPS/subprocess options, two-seed launcher, versioned manifests, per-checkpoint saves, metrics, stop/resume, and result summaries. Run bounded integration smoke; provide commands for user-run learning pilots. |
| SP07 — Scripted curriculum assessment | Assess elimination, then introduce asymmetric and city families and terrain. Report gates, role performance, draws, retention diagnostics, and timing. Select each lineage's eligible self-play parent without requiring tactical perfection. |
| SP08 — Frozen policies and opponent pool | Load a frozen compatible model as opponent; add pool manifests, sampling, bounded caching, paired evaluation and payoff matrices. Verify opponent weights never change and their transitions never enter PPO. Run a short integration smoke. |
| SP09 — Initial self-play experiment | Prepare/run only the explicitly authorized short blocks; assess fixed benchmarks and historical matches, promotion/rollback, timings, and failure replays. Provide longer-run commands after review. |
| SP10 — Handoff | Publish results, selected checkpoints, reproduction commands, pool histories, limitations, and next curriculum choices. Use the reserved test bank once; retain the tactical suite as a diagnostic. |

Run focused tests for code changes and the full suite at major engine/interface
integration boundaries, following repository instructions. Planning changes need
no test suite. Record completed tickets and decisions in the progress log. Long
training is a separate user-authorized experiment, not part of code completion.

## 11. Approved choices

The user approved all six choices below on 2026-10-25:

1. Use **elimination first**, then pursuit/survival and city modes; warriors and
   open terrain first, with terrain added after the initial pilot.
2. Adopt the match-result table: survival means at least one living unit at the
   deadline; two-city capture also allows victory by eliminating the enemy army;
   ordinary elimination and city-race timeouts are draws.
3. Randomize initiative, count a round as both phases, and heal both sides' cities
   at the round boundary in general matches. Preserve legacy siege timing through
   its compatibility mode.
4. Start with finite-horizon gamma 1.0, bounded turn bonus, and small antisymmetric
   HP/unit/city potentials. Reset the critic and optimizer for this new objective.
5. Use the completed warm-up checkpoints despite their imperfect tactical scores,
   with the stage-2 ancestors retained as fallbacks.
6. Use a small historical opponent pool with script retention; begin with two
   independent training lineages and evaluate their cross-play.

## References

[1] Bansal et al., competitive self-play: reported opponent-specific overfitting
and use of both earlier policies and concurrently trained policies as opponents.
https://openai.com/index/competitive-self-play/

These research results motivate opponent diversity; they do not establish that
our architecture, proposed budgets, or local hardware will achieve comparable
results. The implementation choices and thresholds above are project proposals.
