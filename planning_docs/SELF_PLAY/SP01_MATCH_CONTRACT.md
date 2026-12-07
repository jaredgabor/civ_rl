# SP01 — General match contract and parent receipts

Accepted 2026-10-25: all six choices in Section 11 of
`SELF_PLAY_IMPLEMENTATION_PLAN.md`. Also accepted: mutually lethal combat leaves
the defending target at 1 HP, and automatic +3 unit fortification when a unit
neither moves nor attacks during its phase. Flanking/support is deferred. The
existing range-1/range-2 line-of-sight rule is unchanged.

## Starting policy receipts

Both selected post-kill checkpoints now exist. Their `needs_review` status
reflects the old tactical gate, not an impediment to the explicitly approved
new-objective transfer. The new-task export belongs to SP03; no model has yet
been converted or trained on a general match.

| Seed | Stage-2 ancestor SHA-256 | Post-kill selected source | Selected SHA-256 | Selection and baseline |
|---|---|---|---|---|
| 0 | `2bdec81247966cc208369cf0968611c1787a1eb29555e41a280f36ac9b2ef7a0` | `outputs/rl/tactical-postkill-warmup/seed0/checkpoints/selected.zip` | `99fcab6147254c1fb8d1dacee2ee5ca9e9994409e4544711bb4deb0592884f3e` | Selected update 448: concentrate-defender 18/20 deterministic and 16/20 stochastic against each script; heal 19/20 and 20/20; finish and concentrate-city 20/20 both. Gate passed once, then failed at update 512. |
| 1 | `02afd35c39d139b042718791cff70547136dd961c19046c67f9a42ff8b416446` | `outputs/rl/tactical-postkill-warmup/seed1/checkpoints/selected.zip` | `491b29c463119ebb468eb9fa029615796f240ad85c44d72876d0d6a7402f5a6b` | Selected update 512: concentrate-defender 10/20 deterministic and 7/20 stochastic against each script; earlier tactics 19–20/20. Gate never passed. |

Both selected checkpoints use tactical suite digest
`788de668b982599e078cc7254851df18d9fa6359ae943eb34b9c87a9173bdb8a`
and witness digest
`bd99b8e65550a4d943688deeb33b42b934d16da7f53640148e216ea912ebbeb2`.
The stage-2 ancestors remain available as fallback initialization. SHA-256
receipts refer to the actual on-disk checkpoint files.

## Match and result schema

`MatchSpec` is the general-mode setup. It has zero, one, or two cities, one
starting team per owner, a chosen initiative, a finite round limit, a versioned
ruleset, and an ordered pair of `TeamObjective` records for ATTACKER/DEFENDER.
`MatchResult` has winner (`Owner` or `None`), reason, and completed/current round.
The compatible legacy `ScenarioSpec` continues to use the original outcome
semantics and turn schedule.

Supported objective pairs:

- ELIMINATE/ELIMINATE: no cities; first side to eliminate the other wins,
  deadline draw.
- ELIMINATE/SURVIVE (either assignment): no cities; survivor wins with a living
  unit at the deadline or after eliminating the pursuer.
- CAPTURE_CITY/DEFEND_CITY (either assignment): one city; first valid capture
  wins for capturer, attacker elimination or deadline wins for defender. Defending
  units may all die while the city remains a valid defense objective.
- CAPTURE_CITY/CAPTURE_CITY: two designated cities, one per team; capture or
  eliminating the opposing army wins, deadline draw.

Every atomic action resolves combat and objective termination before phase
change. A round comprises both team phases, beginning with the initiative
owner. The initial initiative is part of the spec. A team without live units
can still EndTurn if its objective remains live. Unit healing and fortification
occur at that team's phase end. Each active city heals once after the second
phase. At the round limit, evaluate the deadline result after both phases and
city healing. A future 1,000-engine-action guard is part of SP04.

## Combat and observation implications

`GENERAL_MATCH_RULES` enables both new rules. If a melee blow and retaliation
would kill both, the target remains at 1 HP; the acting unit dies. The target
may be a unit or city. It does not change ranged fire or damage rounding.
An untouched unit fortifies at EndTurn, including when it heals; the +3 applies
only while it is the target of a unit attack. Moving or attacking clears it.
The bonus does not stack and does not alter a garrisoned city's own strength.
Fortification is stored in game truth and snapshots. SP03 must expose it to
the policy observation; renderers should display it when general-mode replays
are added. `STANDARD_RULES` retains zero fortification and the old mutually
lethal result, so historical siege traces and tactical witnesses remain tied
to their original ruleset.

## Training and checkpoint conversion contract for SP03/SP04

Version the new observation and reward schemas. Encode ownership and objectives
relative to the acting side; legacy attacker inputs must have an explicit
mapping. Copy only compatible encoder/action-scorer tensors from each parent.
For an expanded linear input, copy original columns and initialize new columns
to zero; verify equal actor logits on mapped legacy states. Reset critic head,
optimizer moments, and learning-rate schedule for the new task. Preserve
source hashes, conversion version, feature mapping, and validation receipts in
the converted checkpoint. Check that either seat and zero-city games produce
legal masked actions before any training.

SP04 uses finite-horizon gamma=1.0, GAE lambda=0.95, terminal rewards +1/-1/0,
and an early decisive win bonus capped at 0.10, antisymmetric between teams.
Shaping uses small signed relative HP, survival, and designated-city damage
potentials, zero at terminal. Do not apply old capture reward or its inverse
discount compensation to general matches. The match objective, result reason,
and all intervening opponent events must be visible to the reward boundary.
