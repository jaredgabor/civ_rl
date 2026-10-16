# Civ-RL implementation progress

Current milestone: Step 1 varied placements — P07 handoff complete.

| Ticket | Status | Validation | Decision or note |
| --- | --- | --- | --- |
| T01 | Complete | Focused/full pytest: 1 passed; Ruff lint/format passed; locked offline sync made no changes. | Existing uv environment retained; pytest root import configured. |
| T02 | Complete | Focused pytest: 14 passed; full pytest: 15 passed; Ruff lint/format passed. | Fixed immutable unit/rules definitions and domain IDs. |
| T03 | Complete | Focused pytest: 12 passed after review fix; full pytest: 34 passed; Ruff lint/format passed. | Static odd-row map, validated terrain/features, canonical rivers, distance, and legacy ID decoder. |
| T04 | Complete | Focused visibility pytest: 7 passed; full pytest: 34 passed; Ruff lint/format and diff check passed. | Range-2 shot needs at least one clear shared intermediate tile; prototype renderer color lookup adjusted to separate terrain/features. |
| T05 | Complete | Focused pytest: 8 passed; full pytest: 42 passed; Ruff lint/format and diff check passed. | Stable array-backed IDs, immutable views, bounded HP, per-turn reset, persistent zero-HP city; removed prototype garrison/strength logic. |
| T06 | Complete | Focused pytest: 19 passed; full pytest: 61 passed; Ruff lint/format and diff check passed. | State owns copies of map/entities, preserves seeded RNG across copies, derives occupancy, validates bounds/uniqueness/HP/terminal consistency, and exports immutable snapshots. |
| T07 | Complete | Focused pytest: 8 passed; full pytest: 69 passed; Ruff lint/format and diff check passed. | Typed immutable actions/events, pure legal discovery, city-only attacks, fixed-order action list, and shared river movement quote; full-movement river exception requires no prior move. |
| T08 | Complete | Focused pytest: 18 passed; full pytest: 87 passed; Ruff lint/format and diff check passed. | One-hex resolver uses T07's shared movement quote, emits a before/after event, and leaves rejected actions unchanged; full-budget river crossing consumes all MP. |
| T09 | Complete | Focused pytest: 17 passed; full pytest: 104 passed; Ruff lint/format and diff check passed. | Capped exponential damage with half-up rounding; simultaneous melee retaliation, ranged no-retaliation, zero-HP persistence, and living capture-capable melee-only capture. |
| T10 | Complete | Focused pytest: 17 passed; full pytest: 121 passed; Ruff lint/format and diff check passed. | Validated one-city scenario specification and atomic Game facade; idle-unit/city healing, turn reset, immediate capture/all-dead outcomes, turn-20 timeout, reproducible reset/events. |
| T11 | Complete | Focused pytest: 9 passed; full pytest: 130 passed; Ruff lint/format, diff check, and runnable victory example passed. | Frozen 6×6 two-warrior/one-slinger benchmark; versioned named traces and golden action/event/final-state summaries; victory turn 3, melee-only defeat turn 3, timeout turn 20; separate river/terrain and archer LoS fixtures. |
| T12 | Complete | Focused pytest: 5 passed; full pytest: 135 passed; Ruff lint/format, diff check, and headless victory CLI passed. | Pure text state/action/event/rejection formatting and `python -m debug.cli`; named or supplied JSON action scripts print each transition without notebook or engine print side effects. |
| T13 | Complete | Focused pytest: 6 passed; full pytest: 141 passed; Ruff lint/format and diff check passed; Agg PNG smoke test produced 800×600 image. | Snapshot-only immutable scene adapter; engine and renderer share odd-row centers/vertices/river edges; static terrain, rivers, city, units, HP, MP, and optional coordinates render without live-state mutation. |
| T14 | Complete | Focused pytest: 6 passed; full pytest: 147 passed; Ruff lint/format and diff check passed; visually inspected temporary opening, damage, and capture PNGs. | Snapshot HUD with turn/side/status/city/selected unit/action/events; movement/damage/heal/death/capture overlays; fixed-size uint8 RGB, explicit PNG save, and axes/figure reuse tests. Zero-damage capture overlays suppressed after visual review. |
| T15 | Complete | Focused pytest: 9 passed; full pytest: 157 passed; Ruff lint/format and diff check passed; victory/defeat/timeout fresh-process replay tests and PNG CLI test passed. Render-free benchmark: 1,109–1,375 actions/s across three 6,000-action samples. | Self-contained schema/ruleset-v1 JSON with full scenario/rules/seed/actions/events/outcome/final snapshot and SHA-256 consistency digest; strict load/verify, step/seek, headless replay CLI, benchmark command, and `ENGINE_READINESS.md` audit. Replay consistency is not cryptographic authentication. |

Post-milestone clarification: HUD unit detail is display-only, not a gameplay
selection or action lock. The engine permits interleaved actions across units,
including unit 0 → unit 2 → unit 0 movement within one turn; the integration
test covers this exact sequence. Full validation: 148 tests, Ruff lint/format,
and diff check passed.

## RL progress

| Ticket | Status | Validation | Decision or note |
| --- | --- | --- | --- |
| R01 | Complete | Focused: 13 passed; full: 170 passed; Ruff lint/format and diff review passed. Library-only masked PPO smoke test updates finite CPU parameters. | Optional `rl` group locked: Gymnasium 1.4.0, SB3/Contrib 2.9.0, Torch 2.14.1, TensorBoard 2.21.0. Existing Python/NumPy retained. Versioned shared config; approved intrinsic turn-20 terminal failure reconciled with T10. |
| R02 | Complete | Focused: 20 passed; full: 190 passed; Ruff lint/format and diff review passed. | 115 fixed action slots, exact engine-derived mask, fresh 35-value float32 observations, canonical-scenario validation. Tested exhaustive ID round trips, victory masks, dead slots, exhausted units, zero-HP uncaptured city, and 0 → 2 → 0 interleaving. |
| R03 | Complete | Focused: 8 passed; full: 198 passed; Gymnasium and SB3 checkers, Ruff lint/format, and diff review passed. | Gymnasium adapter with reproducible independent games, mask-only invalid-request fallback, terminal deadline, headless RGB; task/potential reward decomposition. Golden transition equivalence, telescoping shaping, zero-HP/capture, healing, internal all-dead fixture, and vectorized auto-reset verified. |
| R04 | Complete | Focused: 7 passed; full: 205 passed, no skips; Ruff lint/format and diff review passed. Without RL packages: 189 passed, 3 skipped; RL group restored. Fresh-process replay and rendered CLI verified. | Masked scripted/random/untrained baselines, isolated seeded evaluation, capture-based checkpoint ranking, metrics and digest-linked replay sidecars. Script captures on turn 3; random and untrained sampled baselines each capture 0/50; zero invalid requests. See `RL_BASELINE_REPORT.md`. |
| R05 | Complete | Focused: 4 passed; full: 209 passed; Ruff lint/format and diff review passed. Default 1,024-action smoke: 10 optimizer updates, 8 completed episodes, zero invalid requests, finite loss/KL/returns, 728 wrapped training actions/s excluding validation; fresh-process checkpoint inference passed. Time-budget stop and validation RNG isolation tested. | Four independent masked PPO environments with approved config; initial/latest/selected checkpoints, capture-based validation selection, episode CSV, TensorBoard/CSV optimizer diagnostics, versioned manifest and provenance, bounded CLI, model reload/evaluation. Short smoke still times out and makes no learning claim; selected checkpoint remains the initial weights because validation captures were 0. Final 200-seed bank was not used. |
| R06 step 1 | Complete | Focused preparation tests: 6 passed; full: 211 passed; Ruff lint/format and diff review passed. | Added labeled checkpoint continuation with inherited selection, config/seed/bank validation, and explicit non-bitwise resume semantics. Shared experiment ledger reserves rounded rollouts and charges actual actions and wall time against the 3,000,000-action / 7,200-second cap. |
| R06 step 2 | Complete | 10,240-action check: 100 optimizer updates, 87 episodes, zero invalid requests, fresh-process reload. Continued seed-0 pilot to 249,856 cumulative actions: 2,340 further optimizer updates, 1,719 more episodes, zero invalid requests; finite logged diagnostics and verified failure replay. | Across both segments all 1,806 training episodes timed out. Every validation checkpoint captured 0/50; final mean episode length 139.88/140. At least one training game transiently reduced the city to zero HP but failed to capture; the exact count was not retained in the pilot's episode CSV. Selected checkpoint remains step 0. Shared budget used 249,856 actions and 484.35 seconds. See `R06_PILOT_REPORT.md` for reward-delay diagnosis and a proposed next experiment. No held-out final bank or other seed used. |

Reward experiment planning (2026-10-13): Added
`RL_REWARD_EXPERIMENT_PLAN.md` with the proposed turn-aware capture score,
deadline-damage credit, discount compensation, and 36th observation feature
(accepted action count). Ordered RE01–RE03 implementation tickets cover reward
contracts, reporting/controls, and comparison preflight. The staged experiment
compares the saved pilot and a fresh old-reward control using the same expanded
observation, retaining the shared compute cap and a review boundary after the
two seed-0 pilots. Planning only; no code or training changes. Validation:
reviewed against current reward, encoder, evaluator, trainer, and budget code;
document arithmetic and whitespace checked.

| Reward follow-up | Status | Validation | Decision or note |
| --- | --- | --- | --- |
| RE01 | Complete | Focused reward/codec/env/config: 50 passed; full RL-enabled suite: 220 passed; Ruff lint/format and diff checks passed. | 36th observed feature is accepted action count/140; config, observation, and reward contracts are v2; action contract stays v1. Named `legacy` and `turn-damage-v2` presets use the same 36-feature input. V2 terminal task reward cancels action discount; potential shaping is unchanged. No engine change. |
| RE02 | Complete | Focused evaluation/train/budget: 16 passed; full RL-enabled suite: 223 passed; Ruff lint/format and diff checks passed. | Training CSV records discounted returns, outcome score, compensation, action mix, and transient zero-HP status. Evaluation v2 adds capture-only action statistics and timeout damage metrics; manifests and replay sidecars record reward coefficients. Train/evaluate CLIs select presets, old checkpoints fail contract checks, and standalone evaluation time can be charged to the existing ledger. Same-preset continuation and mismatched-preset rejection tested. |
| RE03 | Complete | Focused reward/evaluation/comparison: 21 passed; full RL-enabled suite: 227 passed; Ruff lint/format and diff checks passed. 1,024-action v2 training preflight: 10 updates, 8 completed episodes, zero invalid requests; fresh-process reload and verified comparison export passed. | `rl.compare` reads v1/v2 saved validation reports without checkpoint loading, marks exact/unmatched steps, handles missing historical fields, and plots gameplay outcomes. The saved pilot's final 0/50 captures and 139.88 actions/game were reproduced. Preflight latest had 0/50 captures and deterministic timeout; it is too short for a learning claim. See `R06_REWARD_PREFLIGHT_REPORT.md`. Shared ledger now records 250,880 training actions. |

R06 reward experiment Stages A–B (2026-10-13): Complete. V2 and legacy-36 each
trained from identical initial weights for 249,856 actions in matching segments.
Each first reached 50/50 validation captures at 35,840 actions. Selected v2
step 61,440 and selected legacy step 112,640 both captured on turn 2 and won
50/50 on fresh-process stochastic validation; both 10-action deterministic
victory replays verified against the engine. Final latest checkpoints won 50/50
and 49/50 respectively; original 35-feature pilot stayed 0/50. Training had
zero invalid requests and finite reward/optimizer diagnostics. Matched
comparison covered all 12 checkpoint steps. Shared ledger: 750,592 actions
used, 2,249,408 remaining; 1,358.56 s charged, 5,841.44 s remaining.
See `R06_REWARD_SEED0_COMPARISON.md` and the ignored artifacts under
`outputs/rl/r06-seed0-20261013/`. The reserved 200-game final bank was not
used. No engine, reward, observation, or trainer code was changed in these
experiment stages.

R06 reward experiment Stage C (2026-10-13): Complete. Seeds 1 and 2 trained
for both presets at 249,856 actions each, with identical initial weights
within each seed and the same 12 validation steps. All eight new segments
completed with zero invalid requests, finite diagnostics, and no budget stop;
v2 reward identities held on every completed training episode. All six selected
checkpoints (seeds 0–2, both presets) achieved deterministic turn-2 capture
and 200/200 captures on the reserved final bank. The new reward met the 2/3
seed target at 3/3, but legacy also met it at 3/3; no reward advantage was
established. All final-bank seed ranges, reward diagnostics, and 12
representative replays verified. Three-seed comparison has 12 exactly matched
steps and no unmatched steps. Full RL-enabled suite: 227 passed; Ruff lint and
format passed. Shared ledger: 1,750,016 actions and 3,061.53 s used;
1,249,984 actions and 4,138.47 s remain. See `R06_REWARD_STAGE_C_REPORT.md`.
No code or gameplay settings changed in Stage C.

Current blockers: None. The fixed-map benchmark cannot establish
generalization or a causal reward advantage; those would require separately
scoped experiments.

Next work: Review the Stage C report. R07 is the trained-policy demonstration
and teaching walkthrough. Do not begin R07 as part of Stage C.

Follow-on planning (2026-10-13): Added `NEXT_STEPS_ROADMAP.md` and
`STEP1_PLACEMENT_IMPLEMENTATION_PLAN.md`. The Step 1 proposal defines ordered
P01–P07 tickets for varied open-map starting positions, reproducible layout
splits, environment sampling, placement evaluation, and bounded training.
Existing position features and action IDs remain sufficient; scenario
validation, reset behavior, and evaluation contracts need expansion. Budgets,
suite sizes, and acceptance thresholds are proposed for review. This planning
work changed no engine/RL code and ran no training; the R07 boundary remains.
Validation: checked against current scenario, observation, action, environment,
reward, evaluation, checkpoint, and training code; local document links and
whitespace checked.

| Placement ticket | Status | Validation | Decision or note |
| --- | --- | --- | --- |
| P01 | Complete; suite accepted | Focused placement/controller/suite tests: 9 passed; full RL-enabled suite: 236 passed; Ruff lint/format and diff checks passed. Fresh-process generation reproduced the 672-layout digest; saved suite loaded and all 672 witness sequences independently replayed through the engine. | Strict `open-siege-placements-v1` family; bounded 384/96/192 split generator, distance/direction/edge/city tags, warrior-swap-safe IDs, digest and corruption checks, separate controller witnesses. Accepted digest `7202ad769defe1cec856b88df3ae6d365f40082000351253521dbf0ecc71f098`. See `STEP1_P01_SUITE_REVIEW.md`. |
| P02 | Complete | Focused placement environment tests: 3 passed; full RL-enabled suite: 239 passed; Ruff lint/format and diff checks passed. | Added versioned canonical/fixed/train-pool environment spec, accepted digest gate, 10% canonical training mixture, independent layout/engine child RNG streams, explicit fixed evaluation cases, unchanged 36-feature/115-action contract, layout metadata, fresh games, and pre-mutation option validation. Historical canonical env behavior remains. |
| P03 | Complete | Focused placement evaluation tests: 5 passed; full RL-enabled suite: 244 passed; Ruff lint/format and diff checks passed. | Named validation/final case banks distinguish layout, engine, and action-sampling seeds. Placement/canonical reports include deterministic and stochastic outcomes, geometry tags, cluster-by-layout intervals, failure diagnostics, and standalone representative replays/sidecars. Lexicographic canonical-retention checkpoint score and baseline/model CLI added; historical v1/v2 reporting remains separate/readable. |
| P04 | Complete | Focused placement training tests: 2 passed; canonical training/evaluation regression: 15 passed; full RL-enabled suite: 246 passed; Ruff lint/format and diff checks passed. | Training CLI accepts the frozen suite, uses independent train-pool workers, evaluates both Step 1 validation banks, selects checkpoints with canonical retention, and records ending layout metadata through vector auto-reset. Manifest v2 persists environment spec, suite path/digest, and case digests; resume rejects mismatches. Historical v1 manifests map to canonical checkpoint loading. Bounded smoke updated finite PPO parameters and made zero illegal requests. Standalone evaluation CLI can charge a separate budget ledger. |
| P05 | Complete; cap approved | Full RL-enabled suite: 246 passed; Ruff lint/format and diff checks passed. Full validation baseline runs, 10,240-action real-suite smoke, fresh-process checkpoint reload, representative replay verification, and 89-row mask/reward audit passed. | Reference: 96/96 deterministic and 192/192 sampled placement captures. Random/untrained: 0 placement captures. Frozen 36-feature checkpoint: 2/96 deterministic and 50/192 sampled transfer captures, retaining 50/50 canonical. Smoke: 100 updates, zero illegal requests, 1/96 deterministic and 13/192 sampled placement captures; canonical gate failed. User approved 10,800 s / 3M actions; ledger migration preserved all P05 charges and case banks. See `STEP1_P05_PREFLIGHT_REPORT.md`. |
| P06 pilot | Complete; review required | Seed 0 reached 249,856 cumulative actions with 2,340 continuation updates, 2,820 continuation episodes, zero invalid requests, finite diagnostics/parameters, exact reward identities, fresh-process selected-checkpoint reproduction, and verified distance-4+ success/failure replays. Focused report/budget tests: 8 passed; full RL-enabled suite: 247 passed; Ruff lint/format and diff checks passed. | Selected/latest step 249,856: placement 26/96 deterministic and 118/192 stochastic; canonical 1/1 and 45/50, exactly passing retention. Validation improved at every checkpoint but distance-4+ deterministic is 1/32. Ledger: 249,856 actions and 878.1 s used; final bank sealed. Report schema v4 adds per-mode tag summaries without changing experiment behavior; v3 remains readable. Recommend frozen continuation to 990,208 actions for seeds 0–2. See `STEP1_P06_PILOT_REPORT.md`. |
| P06 confirmation | Complete; review required | Seeds 0–2 each reached 990,208 cumulative actions with zero invalid requests or time stops. Frozen selected checkpoints passed fresh-process distance-4+ replay verification; finite diagnostics/parameters and reward identities were audited. Held-out final: seed 0 191/192 deterministic and 955/960 stochastic placement; seed 1 187/192 and 956/960; seed 2 187/192 and 958/960. Canonical: 1/1 deterministic for all and 200/200, 198/200, 198/200 stochastic. Full RL suite: 247 passed; Ruff lint/format and diff checks passed. | All 3/3 seeds pass every proposed milestone threshold, including each distance stratum, and sharply improve over their corresponding untrained networks. Checkpoints were hashed before the final banks opened; final results did not guide tuning. Ledger: 2,970,624/3,000,000 actions and 6,776.58/10,800 s used, with no incomplete run. See `STEP1_P06_RESULTS_REPORT.md`. |
| P07 | Complete | Verified representative success and failure replays in fresh processes; rendered and visually inspected opening, coordination, capture, and timeout frames. Full RL-enabled suite: 247 passed; Ruff lint/format and diff checks passed. | Added the final Step 1 results/handoff with per-policy held-out performance, original-opening retention, artifact hashes/locations, reproducible commands, honest failure analysis, limitations, and the next recommendation. Step 2 was not started. See `STEP1_PLACEMENT_RESULTS_AND_HANDOFF.md`. |

Current blockers: None. The accepted suite's direction and edge-start coverage
is nonuniform; evaluation reports its tags rather than implying a uniform
geometry distribution. The final banks are consumed and must not become tuning
sets.

Follow-on planning (2026-10-14): The user chose to defer training-scheduling
optimization and proceed directly to Step 2. Added
`STEP2_TERRAIN_IMPLEMENTATION_PLAN.md`, a streamlined six-ticket proposal for
hills, mountains, rivers, a 193-value map-aware observation, retained open-map
training/evaluation, and a capped two-seed experiment. The engine rules remain
unchanged; implementation progress is recorded below.

| Terrain ticket | Status | Validation | Decision or note |
| --- | --- | --- | --- |
| TR01 | Complete; suite accepted | Focused terrain tests: 7 passed; full RL-enabled suite: 254 passed; Ruff lint/format and diff checks passed. Full-suite fresh-process regeneration reproduced the 336-layout digest; all 336 witnesses independently replayed; eight training openings and four longest training capture frames visually inspected. | Strict `terrain-siege-v1` family; exact 192/48/96 profile×distance balance; every named mechanic measurably changes turn-aware approach cost; 304 unique base placements and 336 unique terrain patterns. Accepted digest `96e27dd1e4867ef2c1002da4207bac51395da80959ccb0f1044e003c6013a271`. User noted that future work should prioritize meaningful terrain variation over tight initial-position/distance balance. See `STEP2_TR01_SUITE_REVIEW.md`. |
| TR02 | Complete | Focused observation/config/environment/reward tests: 58 passed; full RL-enabled suite: 258 passed; Ruff lint/format and diff checks passed. | Observation v3 appends exact 36-tile hill and mountain planes plus the frozen 85-edge river plane to the unchanged 36-value dynamic prefix (193 total). Canonical and Step 1 open maps encode zero map planes. Terrain resets implement the frozen 75/20/5 mixture with uniform terrain-profile sampling and independent source/layout/engine RNG streams. Metadata identifies both suite digests and terrain/base layouts. Historical environment-spec v1 plus observation v2 remains explicitly read-only at 36 inputs; terrain is rejected rather than padded. |
| TR03 | Complete | Focused evaluation/training tests: 19 passed plus 4 terrain-specific integration tests; full RL-enabled suite: 262 passed; Ruff lint/format and diff checks passed. Bounded test training reloaded in a fresh model instance with finite updates and zero invalid requests. | Added frozen terrain, 48-layout validation open-regression, 96-layout final open-regression, and expanded canonical banks with distinct seeds. Reports cluster stochastic results by layout and break out terrain profiles/counts by mode. Checkpoint ranking applies canonical and open-retention gates before terrain rates and efficiency. Manifest v3 records both suite identities, the v3 contract, mixture, and all validation digests; reload/resume rejects mismatches. Vector terminal rows preserve complete terrain identity, and representative replay records remain suite-independent. Historical 36-input checkpoint loading validates its own v2 environment without padding. |
| TR04 | Complete; review required | All 336 reference witnesses and 7,232 RL-boundary actions verified; untrained baselines covered 144 terrain, 96 open-regression, and 26 canonical episodes. A 10,240-action smoke completed 100 finite updates, changed all 12 parameter tensors, made zero invalid requests, and reloaded in a fresh process. Focused preflight/integration tests: 5 passed; full RL-enabled suite: 263 passed; Ruff lint/format and diff checks passed. | Untrained and smoke policies captured 0 cities; step 0 remained selected on the exact smoke tie, as intended. Reward/mask/observation/unchanged-invalid-state audits passed. Measured 684 training actions/s and about 39 s per full validation sweep keep the 2M-action/10,800-second cap credible. Representative mixed-terrain failure replay verified and rendered. See `STEP2_TR04_PREFLIGHT_REPORT.md`. |
| TR05 | Complete; milestone not established | Two selected policies were evaluated once on the locked final banks. Seed 0 terrain: 2.1% deterministic / 8.1% stochastic; seed 1: 12.5% / 26.0%. Open regression was 8.3% / 18.8% and 26.0% / 40.1%; canonical was 100% / 98% and 100% / 92%. All reports recorded zero invalid actions. | Neither seed met the frozen overall or stratum thresholds. Seed 0 confirmation accidentally branched from the 10,240-action smoke rather than the pilot, leaving a 750,592-action checkpoint lineage despite 990,208 total seed-0 ledger actions. Final banks are consumed. |
| TR06 | Complete | Representative success/failure replays for both policies verified in fresh processes; eight opening/terminal frames rendered and visually inspected. Full RL-enabled suite, Ruff lint/format, and diff checks passed. | Added `STEP2_TERRAIN_RESULTS_AND_HANDOFF.md` with held-out results, retention, artifact hashes, execution caveat, reproduction commands, limitations, and next recommendation. Defender work was not started. |

Current blockers: The Step 2 learning milestone failed, and the final banks are
consumed. They may be reported but not reused for model selection or tuning.

Next work: Review `STEP2_TERRAIN_RESULTS_AND_HANDOFF.md`. If continuing Step 2,
plan a newly banked open-to-single-terrain-to-mixed curriculum experiment.
Do not add a defender until terrain and open-map behavior are reliable.

Model-migration planning (2026-10-15): The user chose to test a dynamic shared
state–action scorer before curriculum, reward, speedup, or defender work. The
approved implementation sequence is defined in
`MODEL_MIGRATION_IMPLEMENTATION_PLAN.md`; ticket progress follows.

| Model-migration ticket | Status | Validation | Decision or note |
| --- | --- | --- | --- |
| MM01 | Complete; review required | Contract values checked against current observation, action, map geometry, movement, entity capacities, PPO, and benchmark constraints. Full RL-enabled suite, Ruff lint/format, and diff checks passed. | Frozen for review: 42-feature descriptors, seven-int lossless keys, canonical ordering, 256-slot candidate Dict, candidate-scorer metadata/architecture, explicit state-input limitations, and a controlled four-lineage benchmark. No code or training changed. See `MODEL_MIGRATION_MM01_CONTRACT_REVIEW.md`. |
| MM02 | Complete | Focused candidate/action/codec tests: 46 passed; full RL-enabled suite: 281 passed; Ruff lint/format and diff checks passed. | Added versioned lossless typed-action keys, exact 42-value observable descriptors, canonical ordering/deduplication, immutable decision snapshots and digests, legacy legal-set equivalence, and larger-roster adapter coverage. Legal discovery remains the only source of candidates; engine gameplay and replay contracts are unchanged. |
| MM03 | Complete | Focused candidate/environment regression tests: 36 passed; full RL-enabled suite: 287 passed; Ruff lint/format and diff checks passed. | Added a configurable candidate-index Gym Dict environment with cached immutable lists, fresh padded observations/masks, checked stale-digest selection, explicit overflow, mutation-safe invalid handling, terminal empty lists, typed transition equivalence to the legacy wrapper, and vector auto-reset terminal metadata. |
| MM04 | Complete | Focused scorer/policy/rollout tests: 12 passed; full RL-enabled suite: 293 passed; Ruff lint/format and diff checks passed. A bounded real MaskablePPO rollout updated finite parameters with no invalid selections. | Added the independent 40,866-parameter shared scorer/state-only critic and custom MaskablePPO policy. Tests cover padding isolation, permutation equivariance, batched gradients, per-state softmax, identical inference/update distributions, raw Dict rollout preservation, mask equality, optimizer completeness, >115 candidates, and terminal value-only prediction. |
| MM05 | Complete | Focused harness/training/evaluation/policy tests: 28 passed; full RL-enabled suite: 295 passed; Ruff lint/format and diff checks passed. Candidate checkpoints reloaded in a fresh process, resumed with optimizer state, and rejected family/capacity mismatches. | Added explicit `legacy_mlp` and `candidate_scorer` factories, versioned model metadata/contracts, architecture-aware CLI training and evaluation, Dict-safe policy calls, typed action metrics/hashes, normalized legal entropy and candidate-count logging, checkpoint-linked sidecars, and standalone candidate-list replay audits. Historical legacy checkpoints, report versions, sidecar action IDs, baselines, and training paths remain supported. |
| MM06 | Complete; review required | New 36-layout comparison suite: all witnesses verified and zero overlap with the accepted Step 2 suite. Reference/scripted traces passed both interfaces; random/untrained baselines were 0/24. Both 10,240-action smokes and matched seed-0 continuations reached 249,856 cumulative actions with finite diagnostics, changed parameters, exact parent hashes/reward identities, fresh-process reloads, and zero invalid requests. Full validation and repository checks passed. | Software milestone passed, learning hypothesis did not. Latest legacy: terrain 0/12 deterministic and 3/24 stochastic; candidate: 0/12 and 0/24, with no city damage in any validation mode. Legacy/candidate throughput: 591.7/345.6 actions/s. Ledger used 499,712/2,002,944 actions and 1,926.25/10,800 s. Candidate selected checkpoint remains step 0. Final split is sealed. See `MM06_MODEL_MIGRATION_PREFLIGHT_REPORT.md`. |
| MM06B | Smoke complete; user continuation pending | Focused tests: 7 passed; full suite: 299 passed; Ruff lint/format and diff checks passed. Authorized 10,240-action canonical smoke finished in 37.12 s, with 100 optimizer updates, 85 episodes, finite changed weights, zero invalid actions, valid reward identities/sidecars, and fresh-process reload/probe reproduction. | Added opt-in fixed-opening protocol, frozen seeds/scenario/probes, selection and resumable success gate. Smoke captures: 0/1 deterministic, 0/25 stochastic. Selected remains step 0; resume latest at step 10,240. Ledger: 10,240 actions / 42.68 s. No longer training or confirmation launched. Commands and details: `MM06B_FIXED_OPENING_REPORT.md`. |

Current blockers: None for user-run MM06B continuation. Learning remains unproven;
attack probability decreased during the short fixed-opening smoke.

Next work: User runs MM06B continuation using `MM06B_FIXED_OPENING_REPORT.md`.
Then review learning, perform reserved selected-checkpoint confirmation, and
complete the report. MM07 and varied-map training remain pending review.
