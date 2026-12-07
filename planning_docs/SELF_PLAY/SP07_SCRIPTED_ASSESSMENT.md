# SP07 scripted curriculum assessment

2026-10-26. This is the assessment and handoff after the user-run SP06 3v3
pilot. The additional family and terrain results below are evaluations of the
**unchanged SP06 selected policies**. They are transfer baselines, not results
of training on those modes. No long SP07 training was started.

## SP06 completion audit and 3v3 gate

Both runs ended `complete` at 245,760 learner actions. Their selected and latest
checkpoint hashes match the manifests, episode CSV row counts match the recorded
episode totals, all 20 periodic validation reports exist for each seed, and the
parallel launcher recorded exit code zero for both processes. The runner's
stage-transfer restriction and missing episode reward-component columns were
closed during SP07; future runs retain the same optimizer and record the
component totals. Existing SP06 episode CSV files retain their original schema.

| Seed | Eligible 3v3 parent | SHA-256 | Selected 3v3 score | Wall time |
|---|---:|---|---:|---:|
| 0 | `outputs/rl/sp06-scripted-pilot/seed0/checkpoints/selected.zip`, step 184,320 | `6a5a2184a829fd91adef1dc640fcffb032be324cdd649476a18d15183310166c` | 99.35% | 2 h 11 min |
| 1 | `outputs/rl/sp06-scripted-pilot/seed1/checkpoints/selected.zip`, step 159,744 | `54014de788f8fc5fc3792d63af7947180250749bda38a7df0aeb31e2ee1de5b2` | 99.22% | 2 h 02 min |

Both lineages passed the plan's provisional **3v3-only** gate at two consecutive
evaluations before selection. Across those pairs, the lowest deterministic or
stochastic overall score was 98.2%, the lowest individual script score was
96.4%, the largest draw rate was 1.6%, and the largest attacker/defender seat
score gap was 1.9 percentage points. No action-limit guard fired. The bank has
24 layouts; its many paired matches do not constitute 768 independent layouts.
These selected checkpoints are eligible as the initial frozen opponents for
**3v3 elimination self-play** in SP08. Other modes have no promoted parent yet.

The two concurrent pilots took 2 h 11 min in total. Per seed, training used
5,359/5,025 seconds and validation used 2,492/2,304 seconds for seed 0/1.
Training throughput was 45.9/48.9 learner actions per second. Validation is a
substantial part of wall time when adding more families.

## Transfer to other open-terrain objectives

Each selected policy played 768 matches per family on the fixed SP05 bank,
across both seats, both initiatives, four script parameterizations, and both
policy sampling modes. The table shows **deterministic** match scores by role;
stochastic results were similar. Script baseline scores come from 432
script-versus-script matches per family using all three training styles on both
sides. A draw contributes half a win to match score.

| Family | Seed 0 attacker / defender | Seed 1 attacker / defender | Script attacker / defender |
|---|---:|---:|---:|
| 3v3 elimination | 99.0% / 99.2% | 100.0% / 99.2% | 48.1% / 51.9% |
| 3v2 elimination | 100.0% / 38.0% | 100.0% / 22.9% | 99.5% / 0.5% |
| 3v1 pursuit / survival | 76.6% / 0.0% | 76.0% / 0.0% | 100.0% / 0.0% |
| Siege / defense | 21.6% / 65.6% | 0.0% / 71.9% | 44.3% / 55.7% |
| Two-city race | 88.0% / 81.8% | 87.5% / 77.1% | 48.8% / 51.2% |

The 3v2 smaller side is difficult even for scripts, so a raw 50% gate would
misstate progress. The 3v1 survivor lost all 432 script baseline matches and
almost every learned-policy match. This does **not** prove survival is
mathematically impossible, but it gives no useful positive outcome signal for
the current full-HP, open-terrain, 20-round setup. Do not promote or train that
role to a win-rate gate until its horizon/layout/objective is reviewed. Siege
attack is the clearest trainable gap. City race transfers surprisingly well but
still needs a post-training retention check before broad self-play promotion.
The siege script baseline drew in 329 of 432 games, so its match scores mainly
reflect unresolved matches rather than frequent city captures.
The four-family policy evaluations took 392 and 370 seconds per seed when run
concurrently. All 6,144 policy evaluation matches had zero action-limit hits.

## Terrain introduction

`generator-terrain-v2.json` and `terrain-validation-bank-v2.json` add one
versioned 24-layout-per-family terrain bank. Each family has six layouts each
of hills, mountains, rivers, and mixed terrain. Step-2 terrain density ranges
informed generation. Unit and city starts remain plains; validation checks
passable river endpoints, connected objectives, legal actions, candidate
capacity, and disjoint training fingerprints. These checks do not prove that
either side can force a win. The original open bank regenerates to its prior
digest unchanged.

On the **terrain 3v3 bank**, selected seed 0 scored 93.1% deterministic and
93.5% stochastic; seed 1 scored 92.2% and 91.7%. Script-versus-script 3v3 was
roughly balanced (210 attacker wins, 191 defender wins, 31 draws). Hills and
rivers retained about 98–100% match score; mountains and mixed maps were
roughly 85–87%, mostly because matches drew at the round limit. The terrain
figures use only six layouts per profile and are exploratory. The two terrain
policy evaluations took 142 and 120 seconds. A 16-action terrain transfer run
also completed, including an actual fixed-bank evaluation and a local step
counter reset while retaining the parent's optimizer update count. A 64-action
run verified terrain-profile and reward-component episode logging; a separate
simultaneous two-seed stage-transfer smoke finished with both exits at zero.

## Curriculum and selection decision

The first 3v3 gate is passed, so SP08 can implement a **3v3-only** frozen-policy
opponent using the two parent checkpoints above. The next scripted blocks should
introduce 3v2, then city objectives, then terrain, while retaining earlier
families and checking both roles separately. Keep 3v1 as a diagnostic until its
survivor objective is made meaningfully attainable; changing its horizon or
rules would be a separate gameplay decision. Run commands and review steps are
in `training_resources/general_combat/SP07_CURRICULUM.md`.

Sources: `outputs/rl/sp06-scripted-pilot/seed{0,1}/manifest.json` and selected
validation reports; ignored assessment outputs under
`outputs/rl/sp07-open-family-baseline/`, `sp07-open-script-baselines/`,
`sp07-terrain-baseline/`, and `sp07-terrain-script-baseline/`.
The reserved fresh test bank remains unused.
