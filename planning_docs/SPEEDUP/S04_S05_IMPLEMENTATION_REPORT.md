# S04–S05 — MPS training and routine concurrent seeds

Implemented 2026-10-21. The production `rl.defended_train` and general
`rl.train` commands accept `--device cpu|mps`. CPU remains the default, so
existing commands keep their prior numerical path. An explicit MPS request
checks device availability before creating a training output directory. The
resolved device is recorded in the run manifest and in D08 preflight output.
Both trainers load parent checkpoints on the requested device; `rl.train` also
creates fresh models there. The engine and vector environments stay on CPU,
with SB3/MaskablePPO moving batches to the policy device. Validation preserves
MPS random state as well as CPU random state, so its stochastic predictions do
not change the subsequent training stream. Checkpoints are checked for finite
policy and optimizer values before validation and selection.

`rl.parallel_seeds` retains its D08 command and two-process default. It also
accepts another `rl.*` trainer module, with trainer-specific arguments after a
`--` separator. The launcher supplies each child's distinct seed, parent
checkpoint, and output directory. `--parent-option` chooses the trainer's
checkpoint argument (`checkpoint`, `resume-from`, or `transfer-from`), and
`--device` is forwarded when given. A future trainer needs to accept those
per-seed arguments and write only within its own output. The launcher still
records child commands, per-seed logs and exit codes, total elapsed time,
requested device, and maximum process count. It has no scheduler or evaluation
queue. Independent seeds remain independently resumable.

## Typical two-seed D08 continuation

Use separate eligible checkpoints and a fresh `NEW-RUN` root. `--steps` means
additional attacker decisions **per seed**. On this Mac, `caffeinate -i` keeps
the machine awake during a long run. S01 established the gain for two CPU
trainers. Start with `--device cpu` for concurrent seeds; two simultaneous MPS
trainers have not been assessed for unified-memory pressure. `--max-concurrent
1 --device mps` is available when using the accelerator on one seed at a time.

```sh
UV_CACHE_DIR=/tmp/civ-rl-uv-cache caffeinate -i uv run --locked --group rl \
  python -m rl.parallel_seeds \
  --device cpu \
  --defended-suite outputs/rl/defended-d07-suite-v1-20261020/suite.json \
  --ea08-suite outputs/rl/ea08-variable-plain-proposal-20261020/suite.json \
  --steps 35840 --eval-every 35840 \
  --log-dir outputs/rl/NEW-RUN/launcher-logs \
  --run 0 outputs/rl/d08-warrior-pilot-20261020/seed0-resume1/checkpoints/latest.zip outputs/rl/NEW-RUN/seed0 \
  --run 1 outputs/rl/d08-warrior-pilot-20261020/seed1/checkpoints/latest.zip outputs/rl/NEW-RUN/seed1
```

Inspect each seed's `manifest.json` after a run, especially `trained_steps` if
`--max-seconds` was used. Resume a seed with its own `latest.zip` into another
fresh output directory. The single-seed `rl.defended_train --preflight` command
accepts the same `--device` option and checks checkpoint compatibility without
starting training.

For another trainer, use the generic form; this example shows the argument
shape with `rl.train`, whose continuation flag is `--resume-from`:

```sh
uv run --locked --group rl python -m rl.parallel_seeds \
  --trainer-module rl.train --parent-option resume-from \
  --device cpu --log-dir outputs/rl/NEW-RUN/launcher-logs \
  --run 0 outputs/rl/PARENT-0/checkpoints/latest.zip outputs/rl/NEW-RUN/seed0 \
  --run 1 outputs/rl/PARENT-1/checkpoints/latest.zip outputs/rl/NEW-RUN/seed1 \
  -- --steps 1024 --model-family entity_attention_scorer
```

Supply all scenario-specific options after `--`; the launcher reserves
`--seed`, the parent checkpoint option, `--output`, and `--device`. The shared
arguments may contain `{seed}`, `{output}`, or `{checkpoint}` placeholders,
expanded separately for each process. For example, an experiment root can be
`outputs/rl/NEW-RUN/seed{seed}` when each run output is beneath that root
(for example `outputs/rl/NEW-RUN/seed0/run`).
The source checkpoints must satisfy the selected trainer's own lineage and
scenario-contract checks.

## Validation

The completed D08 seed-0 checkpoint passed MPS preflight with policy and
optimizer state intact. A 1,024-action MPS continuation under ignored
`outputs/rl/s04-mps-smoke-20261021/` completed its normal 70-episode
validation and saved a checkpoint. That checkpoint passed read-only CPU and
MPS continuation preflights with intact optimizer state. The general
`rl.train` entry point also completed 1,024 actions and two validations under
ignored `outputs/rl/s04-general-mps-smoke-20261021/`; it had 10 optimizer
updates and zero invalid actions. Its two evaluations took about 280 of 324
elapsed seconds. This is an inference-heavy canonical smoke and is **not**
evidence that MPS speeds that scenario up.

The generic launcher started seed-0 and seed-1 D08 preflights concurrently
through its `--` argument interface. Both exited successfully, retained
separate logs, and reported intact optimizer state. Its summary recorded the
trainer module, two-process limit, requested CPU device, child commands, and
exit codes. The focused tests and full 449-test suite passed; repository-wide
Ruff lint and format checks passed. S03 remains the throughput evidence for
MPS on D08. These implementation smokes establish operation, not learning
equivalence or performance on future scenario families. The environment stays
on CPU and SB3 retains its normal rollout buffer, so this work does not
introduce a new GPU data pipeline.
