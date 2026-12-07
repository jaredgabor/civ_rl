# Civ-RL implementation progress

Current milestone: self-play experiments — SP09 pilot assessed; no policy promoted.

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
| T15 | Complete | Focused pytest: 9 passed; full pytest: 157 passed; Ruff lint/format and diff check passed; victory/defeat/timeout fresh-process replay tests and PNG CLI test passed. Render-free benchmark: 1,109–1,375 actions/s across three 6,000-action samples. | Self-contained schema/ruleset-v1 JSON with full scenario/rules/seed/actions/events/outcome/final snapshot and SHA-256 consistency digest; strict load/verify, step/seek, headless replay CLI, benchmark command, and `planning_docs/ENGINE/ENGINE_READINESS.md` audit. Replay consistency is not cryptographic authentication. |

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
| R04 | Complete | Focused: 7 passed; full: 205 passed, no skips; Ruff lint/format and diff review passed. Without RL packages: 189 passed, 3 skipped; RL group restored. Fresh-process replay and rendered CLI verified. | Masked scripted/random/untrained baselines, isolated seeded evaluation, capture-based checkpoint ranking, metrics and digest-linked replay sidecars. Script captures on turn 3; random and untrained sampled baselines each capture 0/50; zero invalid requests. See `planning_docs/RL/RL_BASELINE_REPORT.md`. |
| R05 | Complete | Focused: 4 passed; full: 209 passed; Ruff lint/format and diff review passed. Default 1,024-action smoke: 10 optimizer updates, 8 completed episodes, zero invalid requests, finite loss/KL/returns, 728 wrapped training actions/s excluding validation; fresh-process checkpoint inference passed. Time-budget stop and validation RNG isolation tested. | Four independent masked PPO environments with approved config; initial/latest/selected checkpoints, capture-based validation selection, episode CSV, TensorBoard/CSV optimizer diagnostics, versioned manifest and provenance, bounded CLI, model reload/evaluation. Short smoke still times out and makes no learning claim; selected checkpoint remains the initial weights because validation captures were 0. Final 200-seed bank was not used. |
| R06 step 1 | Complete | Focused preparation tests: 6 passed; full: 211 passed; Ruff lint/format and diff review passed. | Added labeled checkpoint continuation with inherited selection, config/seed/bank validation, and explicit non-bitwise resume semantics. Shared experiment ledger reserves rounded rollouts and charges actual actions and wall time against the 3,000,000-action / 7,200-second cap. |
| R06 step 2 | Complete | 10,240-action check: 100 optimizer updates, 87 episodes, zero invalid requests, fresh-process reload. Continued seed-0 pilot to 249,856 cumulative actions: 2,340 further optimizer updates, 1,719 more episodes, zero invalid requests; finite logged diagnostics and verified failure replay. | Across both segments all 1,806 training episodes timed out. Every validation checkpoint captured 0/50; final mean episode length 139.88/140. At least one training game transiently reduced the city to zero HP but failed to capture; the exact count was not retained in the pilot's episode CSV. Selected checkpoint remains step 0. Shared budget used 249,856 actions and 484.35 seconds. See `planning_docs/RL/R06_PILOT_REPORT.md` for reward-delay diagnosis and a proposed next experiment. No held-out final bank or other seed used. |

Reward experiment planning (2026-10-13): Added
`planning_docs/REWARD/RL_REWARD_EXPERIMENT_PLAN.md` with the proposed turn-aware capture score,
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
| RE03 | Complete | Focused reward/evaluation/comparison: 21 passed; full RL-enabled suite: 227 passed; Ruff lint/format and diff checks passed. 1,024-action v2 training preflight: 10 updates, 8 completed episodes, zero invalid requests; fresh-process reload and verified comparison export passed. | `rl.compare` reads v1/v2 saved validation reports without checkpoint loading, marks exact/unmatched steps, handles missing historical fields, and plots gameplay outcomes. The saved pilot's final 0/50 captures and 139.88 actions/game were reproduced. Preflight latest had 0/50 captures and deterministic timeout; it is too short for a learning claim. See `planning_docs/REWARD/R06_REWARD_PREFLIGHT_REPORT.md`. Shared ledger now records 250,880 training actions. |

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
See `planning_docs/REWARD/R06_REWARD_SEED0_COMPARISON.md` and the ignored artifacts under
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
1,249,984 actions and 4,138.47 s remain. See `planning_docs/REWARD/R06_REWARD_STAGE_C_REPORT.md`.
No code or gameplay settings changed in Stage C.

Current blockers: None. The fixed-map benchmark cannot establish
generalization or a causal reward advantage; those would require separately
scoped experiments.

Next work: Review the Stage C report. R07 is the trained-policy demonstration
and teaching walkthrough. Do not begin R07 as part of Stage C.

Follow-on planning (2026-10-13): Added `planning_docs/ROADMAP/NEXT_STEPS_ROADMAP.md` and
`planning_docs/STEP1/STEP1_PLACEMENT_IMPLEMENTATION_PLAN.md`. The Step 1 proposal defines ordered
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
| P01 | Complete; suite accepted | Focused placement/controller/suite tests: 9 passed; full RL-enabled suite: 236 passed; Ruff lint/format and diff checks passed. Fresh-process generation reproduced the 672-layout digest; saved suite loaded and all 672 witness sequences independently replayed through the engine. | Strict `open-siege-placements-v1` family; bounded 384/96/192 split generator, distance/direction/edge/city tags, warrior-swap-safe IDs, digest and corruption checks, separate controller witnesses. Accepted digest `7202ad769defe1cec856b88df3ae6d365f40082000351253521dbf0ecc71f098`. See `planning_docs/STEP1/STEP1_P01_SUITE_REVIEW.md`. |
| P02 | Complete | Focused placement environment tests: 3 passed; full RL-enabled suite: 239 passed; Ruff lint/format and diff checks passed. | Added versioned canonical/fixed/train-pool environment spec, accepted digest gate, 10% canonical training mixture, independent layout/engine child RNG streams, explicit fixed evaluation cases, unchanged 36-feature/115-action contract, layout metadata, fresh games, and pre-mutation option validation. Historical canonical env behavior remains. |
| P03 | Complete | Focused placement evaluation tests: 5 passed; full RL-enabled suite: 244 passed; Ruff lint/format and diff checks passed. | Named validation/final case banks distinguish layout, engine, and action-sampling seeds. Placement/canonical reports include deterministic and stochastic outcomes, geometry tags, cluster-by-layout intervals, failure diagnostics, and standalone representative replays/sidecars. Lexicographic canonical-retention checkpoint score and baseline/model CLI added; historical v1/v2 reporting remains separate/readable. |
| P04 | Complete | Focused placement training tests: 2 passed; canonical training/evaluation regression: 15 passed; full RL-enabled suite: 246 passed; Ruff lint/format and diff checks passed. | Training CLI accepts the frozen suite, uses independent train-pool workers, evaluates both Step 1 validation banks, selects checkpoints with canonical retention, and records ending layout metadata through vector auto-reset. Manifest v2 persists environment spec, suite path/digest, and case digests; resume rejects mismatches. Historical v1 manifests map to canonical checkpoint loading. Bounded smoke updated finite PPO parameters and made zero illegal requests. Standalone evaluation CLI can charge a separate budget ledger. |
| P05 | Complete; cap approved | Full RL-enabled suite: 246 passed; Ruff lint/format and diff checks passed. Full validation baseline runs, 10,240-action real-suite smoke, fresh-process checkpoint reload, representative replay verification, and 89-row mask/reward audit passed. | Reference: 96/96 deterministic and 192/192 sampled placement captures. Random/untrained: 0 placement captures. Frozen 36-feature checkpoint: 2/96 deterministic and 50/192 sampled transfer captures, retaining 50/50 canonical. Smoke: 100 updates, zero illegal requests, 1/96 deterministic and 13/192 sampled placement captures; canonical gate failed. User approved 10,800 s / 3M actions; ledger migration preserved all P05 charges and case banks. See `planning_docs/STEP1/STEP1_P05_PREFLIGHT_REPORT.md`. |
| P06 pilot | Complete; review required | Seed 0 reached 249,856 cumulative actions with 2,340 continuation updates, 2,820 continuation episodes, zero invalid requests, finite diagnostics/parameters, exact reward identities, fresh-process selected-checkpoint reproduction, and verified distance-4+ success/failure replays. Focused report/budget tests: 8 passed; full RL-enabled suite: 247 passed; Ruff lint/format and diff checks passed. | Selected/latest step 249,856: placement 26/96 deterministic and 118/192 stochastic; canonical 1/1 and 45/50, exactly passing retention. Validation improved at every checkpoint but distance-4+ deterministic is 1/32. Ledger: 249,856 actions and 878.1 s used; final bank sealed. Report schema v4 adds per-mode tag summaries without changing experiment behavior; v3 remains readable. Recommend frozen continuation to 990,208 actions for seeds 0–2. See `planning_docs/STEP1/STEP1_P06_PILOT_REPORT.md`. |
| P06 confirmation | Complete; review required | Seeds 0–2 each reached 990,208 cumulative actions with zero invalid requests or time stops. Frozen selected checkpoints passed fresh-process distance-4+ replay verification; finite diagnostics/parameters and reward identities were audited. Held-out final: seed 0 191/192 deterministic and 955/960 stochastic placement; seed 1 187/192 and 956/960; seed 2 187/192 and 958/960. Canonical: 1/1 deterministic for all and 200/200, 198/200, 198/200 stochastic. Full RL suite: 247 passed; Ruff lint/format and diff checks passed. | All 3/3 seeds pass every proposed milestone threshold, including each distance stratum, and sharply improve over their corresponding untrained networks. Checkpoints were hashed before the final banks opened; final results did not guide tuning. Ledger: 2,970,624/3,000,000 actions and 6,776.58/10,800 s used, with no incomplete run. See `planning_docs/STEP1/STEP1_P06_RESULTS_REPORT.md`. |
| P07 | Complete | Verified representative success and failure replays in fresh processes; rendered and visually inspected opening, coordination, capture, and timeout frames. Full RL-enabled suite: 247 passed; Ruff lint/format and diff checks passed. | Added the final Step 1 results/handoff with per-policy held-out performance, original-opening retention, artifact hashes/locations, reproducible commands, honest failure analysis, limitations, and the next recommendation. Step 2 was not started. See `planning_docs/STEP1/STEP1_PLACEMENT_RESULTS_AND_HANDOFF.md`. |

Current blockers: None. The accepted suite's direction and edge-start coverage
is nonuniform; evaluation reports its tags rather than implying a uniform
geometry distribution. The final banks are consumed and must not become tuning
sets.

Follow-on planning (2026-10-14): The user chose to defer training-scheduling
optimization and proceed directly to Step 2. Added
`planning_docs/STEP2/STEP2_TERRAIN_IMPLEMENTATION_PLAN.md`, a streamlined six-ticket proposal for
hills, mountains, rivers, a 193-value map-aware observation, retained open-map
training/evaluation, and a capped two-seed experiment. The engine rules remain
unchanged; implementation progress is recorded below.

| Terrain ticket | Status | Validation | Decision or note |
| --- | --- | --- | --- |
| TR01 | Complete; suite accepted | Focused terrain tests: 7 passed; full RL-enabled suite: 254 passed; Ruff lint/format and diff checks passed. Full-suite fresh-process regeneration reproduced the 336-layout digest; all 336 witnesses independently replayed; eight training openings and four longest training capture frames visually inspected. | Strict `terrain-siege-v1` family; exact 192/48/96 profile×distance balance; every named mechanic measurably changes turn-aware approach cost; 304 unique base placements and 336 unique terrain patterns. Accepted digest `96e27dd1e4867ef2c1002da4207bac51395da80959ccb0f1044e003c6013a271`. User noted that future work should prioritize meaningful terrain variation over tight initial-position/distance balance. See `planning_docs/STEP2/STEP2_TR01_SUITE_REVIEW.md`. |
| TR02 | Complete | Focused observation/config/environment/reward tests: 58 passed; full RL-enabled suite: 258 passed; Ruff lint/format and diff checks passed. | Observation v3 appends exact 36-tile hill and mountain planes plus the frozen 85-edge river plane to the unchanged 36-value dynamic prefix (193 total). Canonical and Step 1 open maps encode zero map planes. Terrain resets implement the frozen 75/20/5 mixture with uniform terrain-profile sampling and independent source/layout/engine RNG streams. Metadata identifies both suite digests and terrain/base layouts. Historical environment-spec v1 plus observation v2 remains explicitly read-only at 36 inputs; terrain is rejected rather than padded. |
| TR03 | Complete | Focused evaluation/training tests: 19 passed plus 4 terrain-specific integration tests; full RL-enabled suite: 262 passed; Ruff lint/format and diff checks passed. Bounded test training reloaded in a fresh model instance with finite updates and zero invalid requests. | Added frozen terrain, 48-layout validation open-regression, 96-layout final open-regression, and expanded canonical banks with distinct seeds. Reports cluster stochastic results by layout and break out terrain profiles/counts by mode. Checkpoint ranking applies canonical and open-retention gates before terrain rates and efficiency. Manifest v3 records both suite identities, the v3 contract, mixture, and all validation digests; reload/resume rejects mismatches. Vector terminal rows preserve complete terrain identity, and representative replay records remain suite-independent. Historical 36-input checkpoint loading validates its own v2 environment without padding. |
| TR04 | Complete; review required | All 336 reference witnesses and 7,232 RL-boundary actions verified; untrained baselines covered 144 terrain, 96 open-regression, and 26 canonical episodes. A 10,240-action smoke completed 100 finite updates, changed all 12 parameter tensors, made zero invalid requests, and reloaded in a fresh process. Focused preflight/integration tests: 5 passed; full RL-enabled suite: 263 passed; Ruff lint/format and diff checks passed. | Untrained and smoke policies captured 0 cities; step 0 remained selected on the exact smoke tie, as intended. Reward/mask/observation/unchanged-invalid-state audits passed. Measured 684 training actions/s and about 39 s per full validation sweep keep the 2M-action/10,800-second cap credible. Representative mixed-terrain failure replay verified and rendered. See `planning_docs/STEP2/STEP2_TR04_PREFLIGHT_REPORT.md`. |
| TR05 | Complete; milestone not established | Two selected policies were evaluated once on the locked final banks. Seed 0 terrain: 2.1% deterministic / 8.1% stochastic; seed 1: 12.5% / 26.0%. Open regression was 8.3% / 18.8% and 26.0% / 40.1%; canonical was 100% / 98% and 100% / 92%. All reports recorded zero invalid actions. | Neither seed met the frozen overall or stratum thresholds. Seed 0 confirmation accidentally branched from the 10,240-action smoke rather than the pilot, leaving a 750,592-action checkpoint lineage despite 990,208 total seed-0 ledger actions. Final banks are consumed. |
| TR06 | Complete | Representative success/failure replays for both policies verified in fresh processes; eight opening/terminal frames rendered and visually inspected. Full RL-enabled suite, Ruff lint/format, and diff checks passed. | Added `planning_docs/STEP2/STEP2_TERRAIN_RESULTS_AND_HANDOFF.md` with held-out results, retention, artifact hashes, execution caveat, reproduction commands, limitations, and next recommendation. Defender work was not started. |

Current blockers: The Step 2 learning milestone failed, and the final banks are
consumed. They may be reported but not reused for model selection or tuning.

Next work: Review `planning_docs/STEP2/STEP2_TERRAIN_RESULTS_AND_HANDOFF.md`. If continuing Step 2,
plan a newly banked open-to-single-terrain-to-mixed curriculum experiment.
Do not add a defender until terrain and open-map behavior are reliable.

Model-migration planning (2026-10-15): The user chose to test a dynamic shared
state–action scorer before curriculum, reward, speedup, or defender work. The
approved implementation sequence is defined in
`planning_docs/MODEL_MIGRATION/MODEL_MIGRATION_IMPLEMENTATION_PLAN.md`; ticket progress follows.

| Model-migration ticket | Status | Validation | Decision or note |
| --- | --- | --- | --- |
| MM01 | Complete; review required | Contract values checked against current observation, action, map geometry, movement, entity capacities, PPO, and benchmark constraints. Full RL-enabled suite, Ruff lint/format, and diff checks passed. | Frozen for review: 42-feature descriptors, seven-int lossless keys, canonical ordering, 256-slot candidate Dict, candidate-scorer metadata/architecture, explicit state-input limitations, and a controlled four-lineage benchmark. No code or training changed. See `planning_docs/MODEL_MIGRATION/MODEL_MIGRATION_MM01_CONTRACT_REVIEW.md`. |
| MM02 | Complete | Focused candidate/action/codec tests: 46 passed; full RL-enabled suite: 281 passed; Ruff lint/format and diff checks passed. | Added versioned lossless typed-action keys, exact 42-value observable descriptors, canonical ordering/deduplication, immutable decision snapshots and digests, legacy legal-set equivalence, and larger-roster adapter coverage. Legal discovery remains the only source of candidates; engine gameplay and replay contracts are unchanged. |
| MM03 | Complete | Focused candidate/environment regression tests: 36 passed; full RL-enabled suite: 287 passed; Ruff lint/format and diff checks passed. | Added a configurable candidate-index Gym Dict environment with cached immutable lists, fresh padded observations/masks, checked stale-digest selection, explicit overflow, mutation-safe invalid handling, terminal empty lists, typed transition equivalence to the legacy wrapper, and vector auto-reset terminal metadata. |
| MM04 | Complete | Focused scorer/policy/rollout tests: 12 passed; full RL-enabled suite: 293 passed; Ruff lint/format and diff checks passed. A bounded real MaskablePPO rollout updated finite parameters with no invalid selections. | Added the independent 40,866-parameter shared scorer/state-only critic and custom MaskablePPO policy. Tests cover padding isolation, permutation equivariance, batched gradients, per-state softmax, identical inference/update distributions, raw Dict rollout preservation, mask equality, optimizer completeness, >115 candidates, and terminal value-only prediction. |
| MM05 | Complete | Focused harness/training/evaluation/policy tests: 28 passed; full RL-enabled suite: 295 passed; Ruff lint/format and diff checks passed. Candidate checkpoints reloaded in a fresh process, resumed with optimizer state, and rejected family/capacity mismatches. | Added explicit `legacy_mlp` and `candidate_scorer` factories, versioned model metadata/contracts, architecture-aware CLI training and evaluation, Dict-safe policy calls, typed action metrics/hashes, normalized legal entropy and candidate-count logging, checkpoint-linked sidecars, and standalone candidate-list replay audits. Historical legacy checkpoints, report versions, sidecar action IDs, baselines, and training paths remain supported. |
| MM06 | Complete; review required | New 36-layout comparison suite: all witnesses verified and zero overlap with the accepted Step 2 suite. Reference/scripted traces passed both interfaces; random/untrained baselines were 0/24. Both 10,240-action smokes and matched seed-0 continuations reached 249,856 cumulative actions with finite diagnostics, changed parameters, exact parent hashes/reward identities, fresh-process reloads, and zero invalid requests. Full validation and repository checks passed. | Software milestone passed, learning hypothesis did not. Latest legacy: terrain 0/12 deterministic and 3/24 stochastic; candidate: 0/12 and 0/24, with no city damage in any validation mode. Legacy/candidate throughput: 591.7/345.6 actions/s. Ledger used 499,712/2,002,944 actions and 1,926.25/10,800 s. Candidate selected checkpoint remains step 0. Final split is sealed. See `planning_docs/MODEL_MIGRATION/MM06_MODEL_MIGRATION_PREFLIGHT_REPORT.md`. |
| MM06B | Complete | User-run pilot stopped after consecutive 25/25 validation wins at steps 81,920 and 117,760. The selected step-117,760 checkpoint passed its fresh-process reserved confirmation with 1/1 deterministic and 99/100 stochastic captures; zero invalid actions. | MM06C ancestry uses selected SHA-256 `7f5bfdfe…035ea62a`; the four extra actions in step-117,764 `latest.zip` are excluded. Zero-shot accepted placement validation was 15/96 deterministic and 34/192 stochastic. See `planning_docs/MODEL_MIGRATION/MM06B_FIXED_OPENING_REPORT.md`. |
| MM06C | Pilot complete; accepted as curriculum evidence | The lineage completed 249,856 new actions with zero invalid requests. The selected global-step-343,040 checkpoint achieved 94/96 deterministic and 190/192 stochastic placement-validation captures plus 1/1 and 50/50 canonical captures. The later endpoint was faster but less deterministically reliable, so selection correctly retained the earlier checkpoint. | Selected SHA-256: `1404823e…3c4c90a`. The user chose to move directly to a mountain-routing proof of concept; MM06C's new final bank remains unopened. |
| MM06D | Complete | The full 249,856-action mountain stage completed with zero invalid actions. The selected step-592,896 checkpoint reached 10/12 deterministic and 22/24 stochastic mountain captures, with successes in all distance strata. | Open retention remained 89/96 deterministic and 189/192 stochastic; canonical remained 1/1 and 50/50. This was sufficient proof of mountain routing to expand the curriculum. |
| MM06E | Complete; review required | Core-terrain focused tests passed; full RL-enabled suite: 306 passed; Ruff lint/format and diff checks passed. The smoke and pilot completed 249,856 actions, 2,440 updates, and 7,685 episodes with zero invalid actions and finite, changed parameters. | The selected step-603,136 checkpoint achieved hills 11/12 + 24/24, mountains 10/12 + 23/24, rivers 12/12 + 24/24 (deterministic + stochastic). Open retention was 91/96 + 191/192 and canonical 1/1 + 50/50. Later training regressed, so selection retained the smoke endpoint. See `planning_docs/MODEL_MIGRATION/MM06E_CORE_TERRAIN_REPORT.md`. |

Current blockers: None.

Next work: Review MM06E. Do not continue the current training mixture or open
final banks. The selected core-terrain checkpoint is ready to serve as the
curriculum baseline for the next architecture decision.

Entity-attention planning (2026-10-18): Added
[ENTITY_ATTENTION_IMPLEMENTATION_PLAN.md](MODEL_MIGRATION/ENTITY_ATTENTION_IMPLEMENTATION_PLAN.md)
at the user's request. The proposal covers variable entity observations, joint
spatial self-attention, action-to-state cross-attention, shared scalar scoring,
historical PPO input preservation, and staged comparison against the current
candidate scorer. EA01–EA08 distinguish existing-task learning from variable-size
execution and later generalization experiments. Documentation only; no source
changes or training runs. Local links and whitespace checked.

| Entity-attention ticket | Status | Validation | Decision or note |
| --- | --- | --- | --- |
| EA01 | Complete | Contract reviewed against engine state, rules, action enumeration, existing observation v3, candidate adapter, Gym/SB3 storage, and 12×12 geometry bounds. | Frozen 175-token / 256-candidate contract, exact category fields and references, capture-city role/objective schema, spatial direction/bucket conventions, architecture/initialization, raw-observation memory estimate, touchpoints, and experiment boundary. See `planning_docs/MODEL_MIGRATION/ENTITY_ATTENTION_EA01_CONTRACT.md`. |
| EA02 | Complete | Focused entity observation tests: 13 passed; final full RL-enabled suite: 333 passed; Ruff lint/format and diff checks passed. | Added pure fixed-capacity entity state and candidate snapshots, generalized 12×12 typed keys and descriptor geometry, lossless immutable token references, stable ordering/digests, immutable arrays, role/objective fields, directional river data, and explicit bounds. Covered entity removal and surviving IDs plus 6×6, rectangular 8×5, and 12×12 varied-roster fixtures without builder mutation. |
| EA03 | Complete | Focused entity builder/environment tests: 16 passed; full RL-enabled suite: 322 passed; Ruff lint/format and diff checks passed. | Added the raw-entity Dict Gym environment while retaining the proven candidate lifecycle: exact cached decisions, checked stale/invalid behavior, fresh padded arrays, terminal state tokens with empty candidate masks, atomic reset failure, and vector auto-reset terminal metadata. Canonical reset now correctly retains an explicitly supplied scenario; historical validation remains the default. |
| EA04 | Complete | Focused network tests: 6 passed; full RL-enabled suite: 328 passed; Ruff lint/format and diff checks passed. | Added the frozen 128,534-parameter entity-attention network: category-specific projections, two relation-biased self-attention blocks, signed cube/distance/ownership/river relations, actor-and-subject anchored cross-attention, shared candidate scoring, and a state-only critic. Tests cover token/candidate permutation, masked padding isolation, directional geometry, >115 candidates, batching, finite outputs, and complete gradients. |
| EA05 | Complete | Focused entity policy/persistence tests: 4 passed; combined new/old policy and harness tests: 12 passed; final full RL-enabled suite: 333 passed; Ruff lint/format and diff checks passed. | Added the raw-Dict MaskablePPO adapter and `entity_attention_scorer` family across factories, contracts, metadata, CLI choices, train/resume checks, baselines, evaluation reports, and candidate sidecars. PPO collection preserves raw arrays and masks; old/new log probabilities agree before updates; trained optimizer state and deterministic decisions survive fresh-process reload; incompatible metadata fails; entity replays rebuild every saved candidate mapping. Historical MLP and candidate-scorer paths remain supported. |
| EA06 | Complete; EA07 budget proposed | Focused profiler/network/policy tests: 13 passed; final full RL-enabled suite: 336 passed; Ruff lint/format and diff checks passed. Two isolated 128-action, 10-epoch PPO smokes completed with zero invalid actions, all 83 tensors changed, and finite parameters/diagnostics. | Added a reproducible isolated resource profiler and a real 12×12/20-unit/121-candidate fixture. Initial fixed-padding profiling exposed a 48.97 s / 1.77 GB canonical smoke; valid-row compaction preserved raw observations, reference semantics, and numerical PPO results while reducing it to 2.03 s / 398 MB. Maximum-capacity smoke was 30.73 s / 1.41 GB. Proposed the action-matched EA07 fixed-opening pilot at 249,856 actions per arm with 2 h attention / 1 h scorer caps. See `planning_docs/MODEL_MIGRATION/ENTITY_ATTENTION_EA06_PREFLIGHT_REPORT.md`. |
| EA07 | Complete through open-placement continuation | Both fixed-opening arms passed; attention confirmed success at step 71,680 versus 107,520 for the candidate scorer. Its single-arm transfer then completed 249,856 additional actions with zero invalid actions. The selected endpoint captured 96/96 deterministic and 190/192 stochastic placement-validation games while retaining 1/1 and 50/50 canonical captures. | Entity attention learned fixed and varied open placements successfully. The transfer ran at 66.8 actions/s and showed one transient deterministic-validation decline before recovering at the selected endpoint. See `planning_docs/MODEL_MIGRATION/ENTITY_ATTENTION_EA07_ASSESSMENT.md` and `planning_docs/MODEL_MIGRATION/ENTITY_ATTENTION_EA07_OPEN_PLACEMENT_LAUNCH.md`. |
| EA08 | Mechanical assessment and reward/action-limit revision complete; learning protocol recommended | The selected open-placement checkpoint executed 32 transitions each on fixed 4×4/1-unit, 6×6/3-unit, rectangular 8×5/6-unit, and 12×12/20-unit fixtures with zero invalid actions. All observations/references remained valid; heterogeneous batched inference was legal. Initial reward-v3 validation: 42 focused and 345 full-suite tests passed. Reward-transition continuation: 16 focused tests passed; the actual EA07 reward-v2 latest checkpoint passed continuation validation. Ruff and diff checks passed; the full suite was intentionally not rerun for the continuation change. | Execution through the frozen capacities is supported, but tactical size generalization is unproven. Reward v3 removes the action-count capture bonus, retains the turn bonus, accepts episodes beyond 140 actions, and uses a separate 1,000-action evaluator safety ceiling. The action-count observation saturates above its compatibility scale of 140. Historical reward-v2 checkpoints may be evaluated or explicitly continued under reward v3; continuations record the contract transition. No training or map suites were created. See `planning_docs/MODEL_MIGRATION/ENTITY_ATTENTION_EA08_ASSESSMENT.md`. |

Current entity-attention blocker: None for variable-size attacker-side learning.
Active defender control and multiple-city victory remain outside the v1 engine.

EA08 scenario-suite and training integration follow-up (2026-10-20): Added a
deterministic plains-only factorial suite with 50 train, 22 validation, and 19
test cases. All 91 cases have engine-replayed capture witnesses; accepted digest
`6093159b81f82fcd8a548ac163c6c9b893aa5064e2b1cdabc545a3f824c0ed28`.
The entity environment now trains on a 75% train-split / 25% canonical mixture;
validation has separate layout-generalization and size-interpolation banks and
reports by category, board, and roster. The final test split is sealed from
training and selection and requires explicit final-test authorization on a
completed EA08 `selected.zip`. Transfer is pinned to the actual EA07 selected
step-393,216 checkpoint and records reward v2→v3 while preserving optimizer
state. Focused generator/integration tests: 8 passed; focused compatibility
tests: 38 passed; Ruff and diff checks passed. The real checkpoint and both
validation bank digests passed the transfer preflight. The full suite was
intentionally not run, and no EA08 training was started.

Next entity-attention work: Run the 10,240-action EA08 transfer smoke. If its
artifacts, legal-action audit, and validation execute cleanly, resume for the
remaining 249,856 actions. Keep the final test split closed until checkpoint
selection is complete.

EA08 smoke correction (2026-10-20): The first user-launched smoke stopped after
four actions because episode metrics passed a legal variable-board move through
the legacy 6×6 action-key decoder. Training state, masking, and the action itself
were valid. Entity-attention logging now uses the 12×12 entity-key decoder; a
focused row-7 regression plus training/entity compatibility checks passed (14
tests), as did Ruff and diff checks. The failed ledger and artifacts are retained;
retry from the same EA07 checkpoint under a fresh EA08 experiment root.

EA08 report-finalization correction (2026-10-20): A retry completed all 10,240
actions, then report provenance raised `PackageNotFoundError` because Gymnasium's
distribution metadata was unavailable even though its module imported. All three
RL report writers now fall back to the imported module's `__version__` (or record
`unavailable`) rather than aborting report serialization. `uv run` subsequently
restored the local metadata and reported Gymnasium 1.4.0. Narrow Ruff and diff
checks pass; tests were not rerun. The run's ledger records all 10,240 actions
but status `failed`, so use a fresh run root for a clean smoke result.

EA08 seed-1 catch-up support (2026-10-20): Added a CLI switch to continue the
fixed-opening run after its learning gate, which is required for an auditable
fixed→open transfer. EA08 now accepts either the unchanged pinned seed-0 source
or a seed-1 open-placement checkpoint whose transfer metadata resolves to a
completed, gate-passing seed-1 fixed-opening run with an intact model/optimizer
load. Ruff formatting/lint and diff checks passed; tests and training were not
run. Next action: launch the three seed-1 curriculum stages with separate
ledgers, then review the smoke before continuing EA08.

EA08 seed-0 finalization (2026-10-20): Evaluated the selected seed0-retry2
checkpoint (step 403,456; SHA-256 `41ed4fdd…f3425c11ee`) after pilot selection
was complete. Its validation improved over its step-393,216 starting checkpoint:
layout sampled captures rose from 9/10 to 10/10, and deterministic size
interpolation captures rose from 11/12 to 12/12. On the frozen 19-case test
split it captured 17/19 deterministic and 17/19 sampled episodes, with zero
invalid actions; category results were
board extrapolation 5/6 and 4/6, roster extrapolation 4/4 and 4/4, and joint
extrapolation 8/9 and 9/9. Canonical final retention was 1/1 deterministic and
200/200 sampled, also with zero invalid actions. Reports are stored in the
seed0-retry2 pilot output directory. This completes seed 0 only; EA08 remains
open for seed-1/seed-2 final evaluations and cross-seed reporting.

Defended-city engine work started (2026-10-20): Added active defender turns,
unit-target attack discovery/resolution, friendly city occupancy, a bounded
scripted-policy driver, seeded defended-map generation, and replay encoding for
phase changes. Focused defender tests: 5 passed; existing game/combat/state/
replay tests: 63 passed; Ruff check and format passed for engine/replay and the
new defender tests. The city garrison bonus, capture behavior with a living
garrison, and adjacent-archer attack mode remain pending the user's gameplay
rules. RL/training sources and run artifacts were left untouched. Next: apply
the agreed combat rules, complete engine tests and run the required full suite,
then wire the defended scenarios into the attacker RL environment.

EA08 seed-1 assessment (2026-10-20): Fixed-opening and open-placement each
completed 249,856 actions, and the EA08 smoke completed 10,240. The EA08 pilot
was time-capped at 200,708/249,856 requested actions (status `complete`, zero
invalid actions); its selected step-512,000 checkpoint captured all 22 EA08
validation cases in deterministic and sampled modes. On the same 19-case final
test bank used for seed 0, seed 1 captured 18/19 deterministic and 17/19
sampled, versus seed 0's 17/19 and 17/19. Both retained 1/1 deterministic and
200/200 sampled canonical-final captures, with zero invalid actions. Seed 1's
sampled test captures were slower (mean 7.53 turns / 81.29 actions versus seed
0's 5.18 / 57.24). Checkpoint SHA-256: `70b8f2d0…79e0071c943`. Details and
artifact paths are in `planning_docs/MODEL_MIGRATION/ENTITY_ATTENTION_EA08_ASSESSMENT.md`.
EA08 remains open pending seed 2 and the cross-seed report; the small final
bank does not resolve a one-case difference reliably.

Defended-city D01 (2026-10-20): Complete. Frozen the combat/turn contract in
`planning_docs/DEFENDER/DEFENDED_CITY_IMPLEMENTATION_PLAN.md`: effective city
strength is the maximum of base strength and a living garrison's melee
strength; attacks against a garrisoned city damage only city HP (never the
garrison); the garrison cannot be selected as a unit target; a surviving melee
captor destroys it on capture; adjacent archer attacks remain ranged. Added
focused tests for these rules, garrison movement/targetability, invalid-action
immutability, and legacy phase behavior. Validation: 102 focused and 367 full
tests passed; Ruff lint/format and `git diff --check` passed. No blocker for
D01. Next ticket: D02, completing symmetric unit combat and legality, followed
by D03/D04 engine validation; no RL/training changes were made for D01.

Defended-city D02 (2026-10-20): Complete. Audited the already staged symmetric
unit-combat, legal-action, movement, and garrison code and expanded focused
coverage for range-2 archer attack execution and blocked line of sight,
movement/attack budgets, invalid target immutability, simultaneous deaths,
vacated-tile occupancy, defender-phase `ATTACKERS_DESTROYED`, phase-end healing,
passive timing after defender death, and deterministic replay. Updated the
`Game` facade description to include defended cities. Validation: 25 focused
defender-engine tests passed; Ruff lint/format and `git diff --check` passed.
The full test suite was intentionally deferred at the user's request until a
later ticket. No gameplay blocker identified. Next ticket: D03, defender turns
and scripted-policy driver; no RL/training changes were made for D02.

Defended-city D03 (2026-10-20): Complete. Added an episode-scoped
`ScriptedDefender` that samples its policy once from a seed, retains a separate
seeded route-tie RNG, and records seed, selected policy, per-phase actions,
and the full defender-action trace. The bounded driver uses only legal actions
through `Game.apply`, stops on defender `EndTurn` or terminal outcome, and
supports aggressive, defensive-garrison, and passive behaviors. Fixed reverse
path-cost accounting so route selection charges the tile actually entered;
blocked routes end the phase rather than inventing a move. Validation: 12
focused scripted-defender tests passed, including deterministic replay, policy
ties, movement costs/blocked routes, city-adjacency/HP restrictions, range-2
line of sight, terminal interruption, and the action guard. Ruff lint/format
and diff checks passed. The full suite remains deferred at the user's request
until D04. No blocker; next ticket: D04 scenario generation and Phase 1 engine
validation. RL/training integration was not started.

Defended-city D04 / Phase 1 exit (2026-10-20): Complete. The versioned
plains-only generator produces unique configuration/seed IDs, exactly one
defender two hexes from its city, and 3–6 attackers; it resamples layouts
without a static garrison route and at least one attacker approach route.
Warriors remain the default; archer layout generation requires explicit
opt-in and does not waive the later warrior-training gate. Generated starts
vary by direction across seeds. The reachability check is not a tactical
win certificate. Engine-only phases for all three scripted policies survived
JSON replay verification. Validation: 152 focused engine/legacy replay tests
passed, including the old passive-city traces; full RL-enabled suite 408
passed; Ruff lint/format and diff/whitespace checks passed. No Phase 1 blocker.
Next ticket: D05, attacker-only RL interface for defended phases, after review;
no RL/training integration or defended training was started.

Defended-city D05 (2026-10-20): Complete. The entity environment now detects a
living defender on reset, samples or accepts an episode-fixed scripted policy,
and resolves its entire phase inside the attacker EndTurn transition. PPO
reward compensation counts attacker decisions, while engine action history,
terminal traces, and diagnostics retain defender actions and damage. Unit
attacks remain legal, masked, losslessly keyed, and token-referenced alongside
city attacks. Entity observation v6/schema v2 uses the two reserved city slots
for garrison occupancy and effective defense, without changing tensor shapes;
candidate action/snapshot versions advanced. Entity replay-sidecar auditing
reconstructs hidden defender actions. Capacity check: the planned 12×12 board
with six attackers, one defender, and one city uses 153/175 tokens and has a
conservative bound of 49/256 candidates. Validation: 46 focused entity,
policy, training, placement, and defended-interface tests passed, including a
real four-step PPO rollout and replay audit; repository-wide Ruff lint/format
and `git diff --check` passed. The full test suite was intentionally deferred
at the user's request until D06. No blocker. Next ticket: D06 checkpoint
continuation and reward contract; no defended training was started.

Defended-city D06 (2026-10-20): Complete. Added audited continuation from
completed selected EA08 entity-attention pilots into a seeded defended vector
environment. D05 reused reserved city features, so checkpoint observation and
action tensor spaces are identical; policy weights, populated optimizer state,
selected step, and update count load intact. The receipt records checkpoint,
manifest, and selection hashes, source/target schemas, reward/config, model
metadata, seeds, and training-state digests. Both real selected checkpoints
passed: seed 0 step 403,456 and seed 1 step 512,000. A bounded in-memory PPO
update advanced the restored optimizer. Historical EA08 checkpoints remain
loadable for non-defended evaluation and same-environment training resume;
one deterministic canonical smoke per checkpoint captured 1/1. Kept reward
contract v3 and city-only shaping pending defended-pilot evidence; hidden
defender actions do not count as PPO reward steps. See
`planning_docs/DEFENDER/D06_CHECKPOINT_AND_REWARD_CONTRACT.md`. Validation:
427 full-suite tests passed, repository-wide Ruff lint/format and diff checks
passed. No blocker. Next ticket: D07 defended and regression suites; no
defended training run was started.

Defended-city D07 (2026-10-20): Complete. Generated and replay-verified 60
warrior-defended layouts (36 train, 12 validation, 12 test) across 3–6
attackers and distinct rectangular/square map designs. All three defender
scripts are balanced; split seeds, shape/roster combinations, and start
geometries are disjoint. Every accepted scenario has a bounded capture
witness, and 22 witnesses attack a garrisoned city (all 20 defensive cases).
Added the explicit 75% defended / 20% EA08 open-placement / 5% canonical
entity-environment sampler, regression manifest, and locked 70-episode
validation / 64-episode test banks. Evaluation can report capture, attacker
elimination, turn-limit/garrison stalemate, and separate strata by family,
shape, attacker count, defender script, and unit kind. Artifacts and protocol:
`planning_docs/DEFENDER/D07_SUITES_AND_EVALUATION_PROTOCOL.md`;
`outputs/rl/defended-d07-suite-v1-20261020/` (ignored, regenerable). Suite
digest: `e784b86ab43c2636c644d74e574003531fbe467d01122f4a294c7b8bb0b65035`.
Validation: 5 focused and 432 full-suite tests passed; repository-wide Ruff
lint/format, `git diff --check`, and saved-suite/bank validation passed.
Decisions: warrior-only D07, no reward/schema change, validation for model
selection and test only after finalization. No long training/evaluation run
started. No current blocker. Next ticket: D08 warrior pilot/gates and then
conditional archer expansion.

D08 preparation (2026-10-20): Added `rl.defended_train` for exact
policy/optimizer continuation from each selected EA08 seed into the D07
75/20/5 mixture. It validates suite/regression/bank identity, evaluates only
the locked validation bank at rollout-safe intervals, selects a checkpoint
with EA08 retention before per-script defended capture, and saves initial,
latest, selected, manifest, and reports. Frozen pilot screening gates: each
script >=3/4 captures per deterministic/stochastic mode; EA08 retention >=85%
per mode; canonical capture in both. Seed-0 and seed-1 read-only preflights
passed with optimizer intact. A separate 1,024-action seed-0 integration smoke
completed and produced resumable checkpoints and a validation report; this is
not the user pilot. See `planning_docs/DEFENDER/D08_WARRIOR_TRAINING_PREP.md`.
No long D08 training run started; D08 remains in progress. Next: user-run
seed-0/seed-1 warrior pilots, assess validation gates, then consider archer
expansion only after the warrior gate.

D08 preparation validation: 3 focused trainer tests and 435 full-suite tests
passed; repository-wide Ruff lint/format and diff checks passed. Both selected
EA08 source checkpoints and the new D08 smoke `latest.zip` passed read-only
preflight. The full seed-0/seed-1 pilot output paths are unused.

D08 interrupted-resume correction (2026-10-20): The user's seed-0 run was
stopped with manifest status `running`; the resume guard had incorrectly
required `complete`, so it rejected the otherwise valid latest checkpoint.
Resume now accepts an interrupted run only when the checkpoint hash matches
its manifest or step-specific validation receipt. The exact seed-0 checkpoint
at step 510,980 passed read-only preflight with optimizer and suite identities
intact. Use the latest checkpoint in a fresh output directory. No new training
was started during this correction.

Validation after the interrupted-resume correction: repository-wide Ruff
lint/format and `git diff --check` passed; 435 full-suite tests passed in
227.85 seconds.

Training speedup S01 (2026-10-21): Complete. Added the lightweight
`rl.parallel_seeds` launcher for independent D08 seed processes, with a
two-trainer default, separate output/log paths, per-seed exit status and
resource usage, and no campaign ledger or evaluation queue. A controlled
4,096-action-per-seed continuation from the completed D08 checkpoints took
431.8 s serially and 239.6 s concurrently (1.80× speedup; 44.5% less wall
time). Both seeds completed with identical serial/concurrent policy and
optimizer state digests, validation results, step/update counts, and zero
invalid actions. An earlier, sleep-affected timing attempt was discarded.
Use two concurrent processes by default for the next D08-style two-seed run
on this Mac; three trainers are unmeasured. Report and usage:
`planning_docs/SPEEDUP/S01_CONCURRENT_SEEDS_REPORT.md`. Validation: 4 focused
launcher tests, 439 full-suite tests, repository-wide Ruff lint/format, and
`git diff --check` passed. No blocker. Next: S02 `SubprocVecEnv` and S03 GPU
benchmarks, in either order; parallel and decoupled evaluation stay deferred.

Training speedup S02 (2026-10-21): Complete. Added a bounded D08
rollout/update benchmark that loads the same suites once for `DummyVecEnv` and
`SubprocVecEnv`, records startup, phase timings, CPU memory, action validity,
and final policy/optimizer identities. One warm-up plus one and two timed
rollout/update comparisons showed only 3–5% overall subprocess speedup:
rollout collection fell from about 4.9 to 2.9 s per cycle, while PPO updates
remained about 47 s. Estimated resident-memory upper bound rose from about
0.7 to 1.6 GB. Matched runs had identical policy/optimizer digests, finite
diagnostics, and zero invalid actions. Decision: keep `DummyVecEnv` in the
production runner; benchmark other environment counts only if a future
workload makes collection a larger share. Report:
`planning_docs/SPEEDUP/S02_SUBPROC_BENCHMARK_REPORT.md`. Validation: 3 focused
tests, 442 full-suite tests, repository-wide Ruff lint/format, and
`git diff --check` passed. No blocker. Next: S03 CPU/MPS benchmark.

Training speedup S03 (2026-10-21): Complete. Extended the bounded D08
benchmark with CPU/MPS selection, synchronized phase timers, Metal memory
observations, and an early unavailable-device check. MPS is built into
PyTorch but requires device access outside this task's sandbox; all timing
runs used `caffeinate -i`. In one warm-up plus one and two timed PPO-cycle
comparisons, MPS cut measured cycle wall time by roughly 20–24% at the
unchanged batch size: PPO updates fell from about 47 to 28 s per cycle,
while rollout inference grew from about 4.9 to 11.7 s. A CPU control with
the same device access confirmed the baseline. Runs completed the expected
steps/updates with zero invalid actions and finite parameters/diagnostics.
MPS used more memory; short throughput results do not establish long-run
learning equivalence. Decision: MPS merits a separate production-support
proposal, but the D08 trainer remains CPU-only. Report:
`planning_docs/SPEEDUP/S03_GPU_BENCHMARK_REPORT.md`. Validation: 4 focused
tests, 443 full-suite tests, repository-wide Ruff lint/format, and
`git diff --check` passed. No blocker to the benchmark. S01–S03 are complete;
parallel/decoupled evaluation remains deferred.

Training speedup S04 (2026-10-21): Complete. Added optional CPU/MPS device
selection to the D08 and general production trainers and recorded the chosen
device in manifests. Both new models and checkpoint continuations use the
selected device; environments remain on CPU with SB3 handling observation and
action-mask batches. Validation now preserves MPS RNG state and checks for
nonfinite policy/optimizer values before saving checkpoints. A D08 MPS
preflight and 1,024-action continuation completed; its 70-episode validation
ran normally, and the saved checkpoint passed CPU and MPS preflights with
optimizer identity intact. The general trainer completed a 1,024-action MPS
smoke, including two evaluations and 10 optimizer updates, with zero invalid
actions. Its evaluations took about 280 of 324 elapsed seconds, so this smoke
does not establish a speed gain for the small canonical case. S03 remains the
D08 throughput evidence. Validation: focused trainer/launcher tests and the
449-test full suite passed; repository-wide Ruff lint/format passed. MPS runs
used `caffeinate -i` with Metal access outside the task sandbox. No blocker.

Training speedup S05 (2026-10-21): Complete. Generalized `rl.parallel_seeds`
to accept a selected `rl.*` trainer, a checkpoint argument name, and shared
trainer options after `--`, including per-seed placeholders for seed, output,
and checkpoint. Existing D08 syntax and its two-process CPU default remain
supported. The launcher still enforces distinct seeds and disjoint output
paths, keeps separate logs and child exit codes, and now records trainer and
requested device in its summary. An actual generic two-seed D08 preflight
launch completed with both child exits zero and optimizer state intact. The
normal concurrent command is documented in
`planning_docs/SPEEDUP/S04_S05_IMPLEMENTATION_REPORT.md` and linked from the
README. Validation: focused launcher tests and the same 449-test full suite,
Ruff lint/format, and diff check passed. No blocker. Concurrent MPS seeds
remain unmeasured for unified-memory pressure; use one MPS trainer at a time
until that is assessed for a real future workload.

## D09–D11 city-attack rewards and tactical diagnostics (2026-10-22)

| Ticket | Status | Validation | Decision or note |
| --- | --- | --- | --- |
| D09 | Complete as an experimental reward option | Deterministic one/two-city, designated-city, dead-unit, blocked-route, terminal-zero, and discounted-loop checks passed. A 1,024-action MPS continuation from audited D08 seed 0 completed with finite state and zero invalid requests; same fixed 70-case bank: defended 8/8, EA08 21/21, canonical 1/1 deterministic/stochastic. | `turn-distance-v1` adds bounded terrain-aware distance-to-attack-position potential; initial-roster slots persist, temporary occupancy is ignored. Old reward and observation/action shapes remain available. No performance advantage established; coefficient not promoted to a longer run. |
| D10 | Complete as experimental unit and combined options | Capture/casualty, timeout after kill, heal loop, mutual kill, wiped attacker, garrison double-count, fixed-roster, and hidden defender-transition checks passed. Separate 1,024-action MPS unit-only/combined continuations: defended 10/6 and 9/9; EA08 21/21 and 22/22; canonical 1/1 both. | `turn-units-v1` and `turn-tactics-v1` version the secondary reward. Friendly HP and enemy destruction are bounded potentials; survival/destruction terminal bonuses total at most 0.02. Both reuse the audited D08 policy/optimizer. Combined results match parent aggregate but do not yet justify adopting coefficients. |
| D11 | Complete | Scenario v2 injured openings serialize/replay; all 28 suite-v2 cases have verified capture witnesses. Four fixed diagnostics are disjoint from 24 train variants; focused tests 38 passed. Selected D08 seed-0/1 baseline diagnostics and unchanged full-episode reports recorded. After D11 code was complete, full pytest: 461 passed; repository Ruff lint/format and diff checks passed. | Suite-v2 digest `49c877fe22892ba6e6e3ee2f48b19c4e03b79137d97e57cc0be2ee493a6102dc`; train boards vary size/shape/HP, validation is fixed. `TacticalEnv` uses the standard entity policy contract. Seed 0 wins immediate-city/city-focus only; seed 1 wins immediate-city only. See `planning_docs/DEFENDER/D09_D11_REWARD_TACTICS_REPORT.md`. |

Current blockers: None for D09–D11 implementation. The bounded ablations are
too short to establish learning benefit, and the four tactical diagnostics
are examples rather than a statistical validation bank. The locked D08 test
bank remains unopened.

Next ticket: D12. Choose/freeze the reward preset before a mixed tactical/D08
continuation. Prefer two concurrent independent CPU seeds or a short
MPS-memory/throughput smoke before running two MPS seeds simultaneously;
S05 has not established that concurrent MPS processes are beneficial.

D12 setup (2026-10-22): Trainer and launch handoff complete; training not
started. Added a split-safe 80% D08 / 20% D11 tactical environment (retaining
D08's conditional 75/20/5 proportions), same-seed audited D08-parent checks,
the frozen `turn-tactics-v1` reward, full-bank plus fixed-tactical validation,
checkpoint selection requiring D08 gates and tactical improvement, provenance,
latest/selected receipts, and same-seed latest-checkpoint continuation. The
generic parallel-seed launcher can run seed 0 and seed 1 concurrently on MPS;
both processes share the GPU. Read-only CPU preflights for seeds 0/1 and MPS
preflights for seeds 0/1 loaded the parent optimizer intact and sampled both
training sources. D12 contract tests were added but not run. Ruff lint/format
and CLI import checks passed. Per user request, no pytest suite and no
transfer smoke or PPO training was run.
Commands, frozen gates, and paths: `planning_docs/DEFENDER/D12_TRAINING_SETUP.md`.
Current blocker: learning outcome and two-process MPS throughput/memory are
unmeasured. Next: user-run two-seed launch, inspect each first validation and
selected/latest receipts, then assess D12 results; do not open the locked test
bank for selection.

Tactical library expansion (2026-10-22): Complete. The active
`training_resources/tactical_city_attack/suite.json` is v3 with 200 cases:
196 train and the original four fixed validation cases, balanced at 50 per
tactic. All 28 original D11 case payloads are retained, and the exact v2 file
is preserved as `suite-v2.json`. The 172 new training cases cover every
width/height pair from 6×6 through 10×10 for each tactic, randomized interior
city starts, and all six unit orientations. They copy HP and turn limits from
original training cases and record their source template. They have no saved
witnesses; load-time checks enforce the requested geometry. Suite digest:
`39bb7e7e5a88f24a7b384bf8175225b3d080cd769eb3438a2f958490b2e6df52`.
Before the user's request to skip unit tests, 16 focused tactical/D12 tests
passed and representative capture sequences succeeded for all 24 tactic ×
direction combinations. The full test run was interrupted at the user's
request. Ruff lint and format checks, suite counts, source-copy comparison,
and diff check passed. No blocker to reviewing the maps. Next: review the
expanded layouts and, if accepted, plan tactical-focused training; the
historical D12 trainer still pins the v2 digest and has not adopted v3.

Tactical library split expansion (2026-10-23): Complete. Added
`training_resources/tactical_city_attack/suite-v4.json` with 400 cases,
retaining all 200 v3 case payloads unchanged. For each of the four tactics,
60 cases are train, 20 validation, and 20 test (240/80/80 overall). The 200
new cases use the same HP templates and adjacency rules, cover all 25 map
dimensions from 6×6 to 10×10 twice per tactic, and span all six directions
within every split. The new cases have no saved witnesses; load-time geometry
and initial-state checks remain. Suite digest:
`788de668b982599e078cc7254851df18d9fa6359ae943eb34b9c87a9173bdb8a`.
Added explicit test-split support to the tactical environment and evaluator.
Validation: six focused tactical tests passed; suite split counts, repository
Ruff lint, and format check passed. At the user's request, the full pytest
run was interrupted after 315 tests passed and was not completed. No map
generation blocker. Next: design the revised tactical curriculum and teach
its trainer to consume v4; the frozen D12 trainer still accepts only v2/v3.

Heal-only tactical restart setup (2026-10-23): Ready for user launch. Added
`rl.tactical_focus_train` for v4 one-tactic training and validation, with
selected/latest same-task continuation. Seed 0 rewinds to selected D12 step
510,980; seed 1 rewinds to selected D12 step 691,208, both before the long
expanded-tactical run. The stage samples only the 60 heal training cases and
evaluates the 20 heal validation cases deterministically and stochastically.
The planned budget is 122,880 actions per seed and evaluation every 12,288
actions (1024-action PPO rollout multiples). Reward and optimizer slots are
preserved; learning rate drops from 0.0003 to 0.0001 to limit drift. Checkpoint
selection uses total validation captures, then deterministic captures, and
keeps the earlier checkpoint on a tie. The test split stays unopened.
Validation: nine focused tactical/D12 tests passed; CPU and unsandboxed MPS
read-only preflights passed for both parents with optimizer identity intact.
A 1,024-action CPU smoke completed, wrote initial/final validation and
checkpoint receipts, and a continuation preflight from its selected checkpoint
passed. No full test suite was run, per user preference. Next: user launches
the two 122,880-action heal runs, then reviews final and selected validation
reports before deciding whether to advance to another tactic.

Tactical curriculum trainer (2026-10-23): Implemented the post-heal sequence
`finish` → `concentrate_city` → `concentrate_defender`, with 10% training
episode sampling for each prior tactic, v4 validation of every active tactic,
two consecutive all-perfect 20/20 deterministic and stochastic checkpoints
for early progression, and a 19/20-per-mode final gate at the 245,760-action
stage cap. A failed gate stops the run for human review. Each stage records
reports, checkpoint receipts, and resumable manifests; the v4 test split is
untouched. Selected heal checkpoints from complete or intentionally interrupted
focus runs are accepted if their receipt shows 20/20 in both modes. Current
selected heal checkpoints are seed 0 step 572,424 and seed 1 step 703,500;
both pass read-only curriculum CPU and MPS preflight with policy and optimizer intact.
Targeted Ruff lint and format checks passed; no training or test suite run.
Launch and review instructions: `planning_docs/DEFENDER/TACTICAL_CURRICULUM_TRAINING.md`.
Next: stop the successful heal processes, then launch the two-seed curriculum;
inspect stage validation and any `needs_review` stop before testing retention
on held-out maps.

Mixed-defender tactical retraining setup (2026-10-23): Complete, training not
launched. Added `heal_until_full` (attack the lowest-HP legal target at full HP;
otherwise EndTurn/heal) and an episode-level 67% healing / 33% aggressive mix
for concentrate-defender training only. Kept the historical defended-city
suite's original three-policy generation and default sampler unchanged. The
frozen 400-case v4 map suite is unchanged. Generated and replay-verified all
240 training capture demonstrations in
`training_resources/tactical_city_attack/train-witnesses-v4.json`, including
all 60 concentrate-defender cases under both policy selections. Added a
seed-0 direct-PPO path and a seed-1 masked actor-imitation warm-up followed by
PPO; both retain 10% each of heal, finish, and concentrate-city. Validation
reports separate aggressive and healing defender success (20 cases × two
sampling modes each), plus the three prior tactics. No reward values changed.
CPU preflights passed for both actual stage-2 parents; one supervised update
and one PPO rollout completed for seed 1, and one PPO rollout completed for
seed 0. These smokes are pipeline checks, not performance evidence. Focused
tests passed, then the full suite passed (472 tests in 215.12 s); repository
Ruff lint and format checks passed. No current code blocker. User launch and
review commands: `planning_docs/DEFENDER/TACTICAL_DEFENDER_MIX_TRAINING.md`.
Next: run the full seed-0 and seed-1 experiments, compare each defender script
and retention tactic on validation, then decide whether to change rewards or
training budget. Keep the v4 test split locked until selection is final.

Decision-focused tactical warm-up (2026-10-24): Implemented a separate
imitation-only trainer (`rl.tactical_warmup_train`) that starts from a passed
stage-2 checkpoint and never launches PPO. It verifies alternate first-hit
orders under both defender scripts, balances batches by opening/second-hit/
completion decisions while retaining 10% each of the three earlier tactics,
and evaluates held-out openings, both teacher-forced second-hit branches,
full-game captures against each script, and earlier-tactic retention. It saves
every validation checkpoint, selects by gated behavior and captures, and
stops after two consecutive gates or at 1,024 updates. PPO handoff accepts
only a gated selected checkpoint and starts with cleared PPO optimizer
moments. The v4 test split remains untouched. A one-update CPU smoke from
seed 0 completed with baseline/post-update reports and no PPO; the one update
was not a performance experiment. Validation: 6 focused tests, full suite
(476 passed), repository Ruff lint/format, and diff whitespace check passed.
No blocker. Next: user reviews launch/review protocol in
`planning_docs/DEFENDER/TACTICAL_DECISION_WARMUP.md`, then runs the bounded
warm-up for seeds 0 and 1. Review the validation gates before any short PPO
probe; do not begin a longer PPO run yet.

Seed-1 warm-up failure replay review (2026-10-24): Replayed the selected
update-960 checkpoint's 16 deterministic concentrate-defender validation
failures under each defender script. Saved verified action-by-action text,
replay JSON, an HTML gallery, and all 758 PNG frames under
`outputs/rl/tactical-decision-warmup/seed1/failure-replay-review-20261024/`.
Both defender scripts produced identical trajectories on these maps because
the defender is killed before it can act. Twelve distinct failures reached
the turn limit and four lost both attackers. The dominant issue is the
post-defender city assault: some policies keep ending turns after fully
healing, while others attack before they can survive retaliation. No PPO
training started. Validation: all 32 replays matched selected checkpoint
reports; 7 focused tests, full suite (477 passed), repository Ruff lint and
format checks passed. No blocker. Next: user visually reviews representative
cases, then decide whether to add decision-balanced post-kill demonstrations
and a recovery/city-attack diagnostic before another warm-up or PPO probe.

Seed-1 post-kill warm-up setup (2026-10-24): Complete; full training not
started. Added `--phase postkill` continuation from the selected seed-1
decision-warm-up checkpoint into a new output directory. The imitation mix
retains 10% each of three prior tactics plus the defender opening and second
hit, and balances the other 50% across recovery, first city attack, later
city attacks, and assault pauses. Validation now checks recovery, the
full-health switch to attacking, and the second city attack, alongside
prior gates and full-game captures. The selected parent measures 20/20
recovery but only 6/20 first city attacks on held-out maps. A gated
post-kill checkpoint can later enter a short PPO probe; failed checkpoints
remain blocked. Validation: 10 focused tests passed, full v4 dataset
generated expected category counts, one-update CPU continuation smoke wrote
baseline/final reports, Ruff lint/format and diff whitespace checks passed.
Per user request, the full unit-test suite was not run. No blocker. Next:
user launches the bounded 512-update MPS continuation command in
`planning_docs/DEFENDER/TACTICAL_POSTKILL_WARMUP.md`, then reviews selected
checkpoint's continuation and capture metrics before deciding on PPO.

Self-play planning (2026-10-25): Added
`planning_docs/SELF_PLAY/SELF_PLAY_IMPLEMENTATION_PLAN.md` for review. Covers
warm-up checkpoint transfer, general engine objectives, relative observations,
rewards, procedural scenarios, scripted opponents, and staged frozen-policy
self-play with a small historical pool. Ten dependency-ordered tickets include
validation and handoff criteria. Source review found single-city and
attacker-specific assumptions in engine, observations, and reward code. Seed 1
post-kill warm-up is complete but its tactical gate did not pass; seed 0 decision
warm-up manifest is marked running and its post-kill artifact is still pending.
Validation: documentation and referenced source paths reviewed; no tests or
training run for this planning task. Next: review the proposed objective results,
round/healing schedule, reward/discount defaults, and checkpoint migration before
implementing SP01.

| Self-play ticket | Status | Validation and decisions | Next |
|---|---|---|---|
| SP01 | Complete, 2026-10-25 | Approved objective, round, reward, and transfer defaults recorded in `planning_docs/SELF_PLAY/SP01_MATCH_CONTRACT.md`. Both post-kill parent checkpoints exist; SHA-256 hashes and selected validation counts recorded. Seed 0 selected update 448 passed its old tactical gate once, but both runs ended `needs_review`. General matches use target-survives mutual lethal and automatic +3 unit fortification; flanking/support deferred. This contract and parent audit are documentation/read-only checks. | SP02 engine integration. |
| SP02 | Complete, 2026-10-25 | Added `MatchSpec`, objective/result contracts, symmetric phases, zero/one/two-city play, either-side city capture, and explicit win/draw reasons. General rules enable target-survives mutual lethal combat and +3 nonstacking fortification; legacy `ScenarioSpec` and `STANDARD_RULES` keep prior behavior. New snapshot/rules codec fields are optional, preserving v1 traces. Focused engine/replay tests passed; full suite **490 passed**; `ruff check .`, `ruff format --check .`, and diff whitespace check passed. First full run exposed the new `UnitView.fortified` field in the v1 golden-summary helper; fixed the helper and reran the suite. | SP03 relative observations and checkpoint migration; expose fortification to policy/rendering in that work. |
| SP03 | Complete, 2026-10-25 | Added versioned match entity schema (relative ownership, both objectives and target refs, initiative, fortification, absent-city masks), reversible action keys, and widened match policy projections. Exported both approved post-kill parents to `outputs/rl/self-play-transfer/seed{0,1}/initial.zip` with SHA/provenance receipts. Copied actor encoder/scorer, zeroed new input columns, reset critic/optimizer; reloaded mapped-legacy actor logits differ by at most 6.20e-6 (seed 0) and 4.77e-6 (seed 1). Focused legacy and match observation/policy tests passed; repository checks recorded with SP04 below. | SP04 match environment and rewards. |
| SP04 | Complete, 2026-10-25 | Added one-sided match Gym boundary with episode-frozen opponent interface, either-seat initiative, hidden opponent-phase actions, opening reward buffer, legal masks, true terminal 1,000-engine-action draw guard, and action-based replay reconstruction. Added antisymmetric gamma-1 HP/survival/designated-city potential and +1/-1/0 terminal payoff with bounded early decisive bonus; no old siege reward. Focused tests covered relative identity, absent cities, opponent-turn termination, invalid-index immutability, reward telescoping, action guard, replay identity, and a 4-decision MaskablePPO rollout. Final full suite **497 passed**; `ruff check .`, `ruff format --check .`, and `git diff --check` passed. No general-match training started. | SP05 generator and scripted opponents. |
| SP05 | Complete, 2026-10-25 | Added seeded, versioned open-terrain generator for five families (3v3, 3v2, 3v1 pursuit/survival, siege/defense, two-city race), full-HP 6x6–10x10 layouts, validation/fingerprint/roundtrip checks, and fixed 24-layout-per-family validation bank under `training_resources/general_combat/` (digest `1d931d6ab4e01524980ebfbb3379481340b811c7532ab9952576ff39a2750c88`). Added a three-hex minimum 3v1 opening separation so the survivor has an initial decision. Added aggressive, cautious, and objective scripts for both seats plus a withheld cautious parameterization; generated five opening PNGs and replay traces under ignored `outputs/rl/sp05-general-combat-review-v2-20261025/`. Focused generator/script/renderer tests **34 passed** and generated-env tests **24 passed** (overlapping sets); repository Ruff checks passed. No exhaustive witnesses or long training. | SP06 runner/evaluator, launch and resume protocol. |
| SP06 | Complete, 2026-10-26 | Added one configurable generated-match PPO runner and fixed-bank evaluator: per-episode family/seat/initiative/script sampling, disjoint training fingerprints, both-seat/initiative deterministic and stochastic validation including a held-out script variant, grouped result reports, per-rollout latest and per-evaluation checkpoints, source/bank/config manifests, CSV/TensorBoard metrics, wall-time/interrupt handling, and optimizer-preserving non-bitwise resume. Existing `rl.parallel_seeds` now launches two MPS runs via the documented command. Bounded CPU/subprocess and MPS/subprocess smokes passed; simultaneous 16-decision seed-0/seed-1 MPS launcher smoke passed (both exit 0, 11.0 seconds). Final focused tests **48 passed**; full suite **526 passed**; `ruff check .`, `ruff format --check .`, and `git diff --check` passed. Fixed a final-checkpoint/wall-time status edge case after the first full pass, then reran the full suite. Pilot commands and inspection guidance are in `training_resources/general_combat/README.md`. No long training or SP07 assessment started. Blockers: none. | SP07 scripted curriculum assessment; user-run pilot may begin. |
| SP07 | Complete, 2026-10-26 | Verified both completed 245,760-action SP06 manifests, matching checkpoint hashes, 20 validation reports per seed, episode counts, and successful parallel launcher. The selected 3v3 parents at steps 184,320 (seed 0) and 159,744 (seed 1) passed two consecutive provisional gates; both exceed 99% selected-bank match score. Added checked selected-checkpoint stage transfer with local action-count reset and preserved optimizer, episode reward-component logging (including opening opponent phase), script-versus-script role baselines, and versioned hills/mountains/rivers/mixed generation with a 120-case terrain bank (digest `469e33bb238b6bc00d3e8a4d1cdcd0a5e1c4f38b2a5cfabc9c55228e59a83cab`). Original open bank digest unchanged. Evaluated both saved parents on four other open families (3,072 games each) and terrain 3v3 (768 games each), plus 2,160 open script baselines and 432 terrain script baselines. The 3v1 survivor won 0/432 scripted matches; hold that role out of a win-rate gate pending scenario review. Terrain 3v3 scores ~92–93%, with mountain/mixed draws concentrated. Real 16-action open-stage, 64-action terrain-stage, and simultaneous two-seed stage-transfer smokes passed (both seed processes exited 0). Final focused tests **41 passed**; full suite **531 passed**; Ruff lint/format and diff whitespace checks passed. Report: `planning_docs/SELF_PLAY/SP07_SCRIPTED_ASSESSMENT.md`; pasteable stage commands: `training_resources/general_combat/SP07_CURRICULUM.md`. No long SP07 training or reserved test-bank use. Blocker only for broader 3v1 promotion; 3v3-only self-play has eligible parents. | SP08 frozen-policy opponent and pool; user-run scripted curriculum blocks can proceed separately. |
| SP08 | Complete, 2026-10-26 | Added hash-checked frozen checkpoint pools, episode-level 50/30/20 latest/history/script sampling (80/20 with no history), bounded eight-policy CPU cache, legal masked policy inference with isolated action RNG, pool-pinned PPO training/resume, and paired both-seat/initiative policy payoff reports. Created ignored seed-0, seed-1, and cross-seed smoke pools from selected SP07 terrain and SP06 anchor checkpoints. Seed-0 CPU/subprocess integration run completed **256 learner decisions** and 7 training matches with 598 engine actions; 6 used policy opponents. Snapshot hashes were unchanged. Cross-seed 4-layout 3v3 payoff check: **127/128 deadline draws**, one elimination win, zero action-guard hits; this is a major SP09 engagement diagnostic. Focused match/SP08 tests **22 passed**; full suite **536 passed**; `ruff check .`, `ruff format --check .`, and `git diff --check` passed. See `planning_docs/SELF_PLAY/SP08_FROZEN_OPPONENT_ASSESSMENT.md` and `training_resources/general_combat/SP08_FROZEN_POOL.md`. No long self-play training or reserved test bank. | SP09: inspect policy-versus-policy passivity, then design a short frozen-opponent pilot and promotion assessment. |
| SP09 pilot | Assessed, 2026-12-05; not promoted | Seed 0 continued from selected SP07 terrain policy for 49,152 open 3v3 learner actions against its frozen current/anchor/script pool. All **914** completed policy-opponent training matches drew at deadline; four-map script scores were 1.000, 0.992, 0.988, 0.992. Both step-12,288 and final checkpoint full 24-layout paired matrices were **768/768 draws** against the parent/self, so no longer unchanged run. A separate 49,152-action exploratory branch from the pre-SP06 transferred checkpoint used a frozen early/current/script pool: policy training matches against early ended 27 wins, 13 losses, 316 draws; against current 0 wins, 2 losses, 231 draws. Its four-map script score reached 0.965. Final full-bank paired play against current: **0 wins, 3 losses, 381 draws** across both directions/modes/seats/initiatives; no promotion. Both runs completed on CPU because MPS was unavailable to this process. Pool and payoff artifacts are under ignored `outputs/rl/sp09-*20261205/`; no code or reward changes, so no tests run. | Finish SP09 diagnosis of missed engagement opportunities; design a changed learning signal or starting-state curriculum before another large training block. |

Interview preparation documents (2026-12-05): Complete. Created a one-page
near-term modeling improvement plan and a two-page PowerPoint presentation
outline in `planning_docs/INTERVIEW/`, grounded in the Step 1, Step 2, SP07,
and SP08 reports. The plan prioritizes diagnosis of learned-policy deadline
draws and a bounded opponent-mixture ablation while preserving gameplay rules
and test-bank discipline. Both DOCX files were rendered and every page visually
checked; the one-page limit passed. No code changed, so tests and Ruff checks
were not run. Personal motivation remains for the user to fill in; an optional
verified replay clip is proposed for the deck. Next: tailor the outline to the
interview audience and create the slides/clip if requested.

## Terrain siege evaluation

The seed-0 mixed-terrain pilot trained on siege and 3v2 elimination with frozen
opponents and scripts. Its selected checkpoint faced its SP07 terrain parent on
24 siege validation layouts with both initiatives. Counting only rows with
`policy_a=candidate` and `policy_b=parent`, deterministic play produced 22
captures, 25 losses and one draw as attacker, and 36 wins and 12 losses as
defender. Sampled play produced 14 captures and 34 losses as attacker, and
42 wins and six losses as defender. Defender wins include eliminating the
attacking army as well as holding the city to the deadline. This comparison
covers one training seed and one parent opponent. Local evidence:
`outputs/rl/sp09-mixed-assessment-siege-full/report.json` and the checkpoint
identities in `outputs/rl/sp09-mixed-assessment-pool/manifest.json`.

README review (2026-12-07): Replaced the Step 2 forecast and stale planning
links with the benchmark progression, the two-player experiments, and a
checkpoint-free replay quickstart. Verified the replay, its PNG frames, the
scripted Gymnasium baseline and nine replay tests against an archive of
tracked files using the installed locked project environment. The docs branch
does not track the scenario banks in `training_resources/`; packaging those
banks would be a separate step for reproducing the later training runs.
