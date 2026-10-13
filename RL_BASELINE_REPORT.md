# R04 baseline report

Measured on 2026-10-12 before the R05 training smoke run. This report records
the R04 review baseline; R05 subsequently added the training harness.

## Results

All evaluations use the canonical `initial-siege` scenario, engine seed 0,
the exact engine-derived legal-action mask, and the approved turn-20 deadline.
Stochastic evaluations use the 50 validation sampling seeds 10000–10049.
The untrained MaskablePPO network uses initialization seed 0. Deterministic
policies get one rollout, since repeating the identical game adds no evidence.

| Policy | Mode | Captures | Mean actions | Result |
| --- | --- | --- | --- | --- |
| Known winning script | Deterministic | 1/1 | 12 | Captures on turn 3 |
| Uniform random legal actions | Stochastic | 0/50 | 106.36 | All reach turn limit |
| Untrained masked network | Stochastic | 0/50 | 106.00 | All reach turn limit |
| Untrained masked network | Deterministic | 0/1 | 140 | Reaches turn limit |

There were **zero invalid action requests**. For each stochastic baseline,
the 95% Wilson interval for capture probability is 0–7.13%; zero observed
captures does not prove success is impossible. The 200-seed final bank remains
unused. These are repeated policy samples on one fixed game, not unseen maps.

The script matches the reference engine actions, events, and state after every
step. This demonstrates that the agent interface can express the known win;
it does **not** demonstrate learning. The initial network provides a starting
point against which later trained policies can be compared.

## Interface and evaluation design

- The wrapper exposes 35 numeric observation values and 115 fixed action slots.
  Every decision can choose any eligible unit: unit 0, then unit 2, then unit 0
  again is allowed within the same turn. There is no unit-selection phase.
- Task rewards are +1 for capture and -1 for failure. Potential shaping uses
  city damage, gamma 0.99, and zero terminal potential. Reports retain both
  components. The winning script's undiscounted shaping return is -0.03125;
  its discounted shaping return is zero, as required by telescoping. Raw
  shaping totals need not be zero and are not the checkpoint selection goal.
- Capture, all-dead defeat, and the intrinsic turn limit are terminal outcomes,
  not truncations. Evaluation aborts on any illegal policy request.
- Evaluation owns a separate environment and preserves caller Python, NumPy,
  and CPU Torch random-generator states. Baseline network evaluation never
  updates weights. Checkpoint ranking prefers a deterministic win, then
  stochastic capture rate, then faster captures; training callbacks come in R05.

## Reproduce and inspect

Run the reference win:

```sh
uv run --locked --group rl python -m rl.evaluate --baseline scripted
```

Run the sampled baselines:

```sh
uv run --locked --group rl python -m rl.evaluate --baseline random --bank validation
uv run --locked --group rl python -m rl.evaluate --baseline untrained --bank validation
uv run --locked --group rl python -m rl.evaluate --baseline untrained --mode deterministic
```

Add `--output outputs/rl/my-review --render` to write a report, verified engine
replay, reward/action-ID sidecar, readable transition log, and opening/final
images. Use a new directory each time; existing results are not overwritten.
Replay verification also runs successfully in a fresh process.

The local review artifacts are under ignored `outputs/rl/r04-review/`:

- `scripted/`: the successful replay and opening/final images.
- `random/`: all episode metrics and the first timeout replay.
- `untrained-stochastic/`: all episode metrics and the first timeout replay.
- `untrained-deterministic/`: the greedy timeout replay and images.

Artifacts are reproducible outputs, not tracked source files. Each report
records configuration/contracts, package versions, lockfile hash, and Git
commit/dirty status. These review runs were generated before the R04 commit,
so their provenance correctly identifies the R03 commit plus a dirty worktree.
Replay sidecars link to the engine record's consistency digest. The evaluator
retains the first replay for each observed outcome, not a hand-picked example.

## Validation and review boundary

- R04 focused tests: 7 passed; full RL-enabled suite: 205 passed, no skips.
- Ruff lint and formatting checks passed; source diffs reviewed.
- With the optional RL dependencies removed: 189 passed, 3 skipped as intended.
  The RL group was subsequently restored.
- The scripted capture frame was visually inspected.

These baseline results were reviewed before R05. No Civ-RL policy had been
trained when they were measured; R01's parameter-update smoke test used a
library-provided toy environment. The later R05 smoke run is recorded in
`IMPLEMENTATION_PROGRESS.md` and is too short to establish learning.
