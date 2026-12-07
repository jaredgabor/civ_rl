# S01 — Concurrent independent seeds

Completed 2026-10-21. The launcher `rl.parallel_seeds` runs the existing
`rl.defended_train` command once per seed in separate operating-system
processes. It defaults to two simultaneous trainers. Each seed keeps its own
checkpoint, output directory, manifest, validation, and log. The launcher
requires distinct seeds and unused, separate output and log directories. It
writes per-seed stdout/stderr to `seed-N.log` and process exit status, elapsed
time, CPU time, peak resident memory, and exact command to `summary.json`.

The launcher does not schedule evaluation, manage an experiment budget, or
resume failed runs. Validation remains synchronous within each trainer. A
failed seed leaves its artifacts in place, does not stop the other seed, and
causes a nonzero launcher exit. Resume a usable `latest.zip` through the
existing single-seed D08 procedure, using a fresh output directory. An
interrupt stops active child process groups; interrupted artifacts remain for
inspection.

## Running two seeds

Run from the repository root. Give each seed its own eligible parent
checkpoint and use a new run root every time. `--steps` means **additional**
actions per seed. The default `--max-concurrent 2` may be set to `1` for
sequential execution; the rest of the command stays the same. On this Mac,
`caffeinate -i` keeps the machine awake during a long run.

```sh
UV_CACHE_DIR=/tmp/civ-rl-uv-cache caffeinate -i uv run --locked --group rl \
  python -m rl.parallel_seeds \
  --defended-suite outputs/rl/defended-d07-suite-v1-20261020/suite.json \
  --ea08-suite outputs/rl/ea08-variable-plain-proposal-20261020/suite.json \
  --steps 4096 --eval-every 35840 \
  --log-dir outputs/rl/NEW-RUN/logs \
  --run 0 outputs/rl/d08-warrior-pilot-20261020/seed0-resume1/checkpoints/latest.zip outputs/rl/NEW-RUN/seed0 \
  --run 1 outputs/rl/d08-warrior-pilot-20261020/seed1/checkpoints/latest.zip outputs/rl/NEW-RUN/seed1
```

Replace `NEW-RUN` and the step count for the next experiment. Inspect both
training manifests after completion: a zero launcher exit means the commands
exited successfully, while a trainer may still have stopped at its optional
`--max-seconds` limit before reaching the requested actions. The suite paths
and parent checkpoints above reproduce the D08 warrior training contract;
future scenarios should supply their own compatible inputs or launcher.

## Controlled D08 comparison

Both modes continued the same completed D08 seed-0 and seed-1 `latest.zip`
checkpoints for 4,096 actions per seed (four PPO rollouts), with the same
35,840-action validation interval. The D08 runner therefore performed its
normal final 70-episode validation once for each seed. No other training job
was active. Both commands used `caffeinate -i`, and benchmark artifacts are
under ignored `outputs/rl/s01-benchmark-awake-20261021/`.

| Measure | Serial, one trainer | Concurrent, two trainers |
| --- | ---: | ---: |
| Time to finish both seeds | 431.8 s | 239.6 s |
| Seed 0 elapsed | 217.2 s | 239.6 s |
| Seed 1 elapsed | 214.6 s | 239.2 s |
| Seed 0 CPU time | 215.8 s | 239.4 s |
| Seed 1 CPU time | 214.2 s | 238.8 s |
| Seed 0 peak resident memory | 724 MB | 708 MB |
| Seed 1 peak resident memory | 750 MB | 700 MB |

Concurrent execution finished **1.80× faster** overall, a **44.5% wall-time
reduction**. Each individual seed ran roughly 10–11% longer because of
contention. Peak resident memory is a per-child measure; two simultaneous
trainers require room for both processes.

All four benchmark manifests are complete with 4,096 trained actions and one
validation report. Each report contains 70 episodes and zero invalid actions.
For each seed, the serial and concurrent runs produced identical policy and
optimizer state digests, training step/update counts, validation episodes,
summary, selection score, and warrior gate. Suite and validation-bank digests
also match. The selected checkpoint was inherited in these short
continuations; neither new endpoint was selected over its parent.

An earlier 8,192-action attempt was interrupted after large wall-clock jumps
consistent with the Mac sleeping. Its partial ignored artifacts are under
`outputs/rl/s01-benchmark-20261021/` and are **not** used in this comparison.
This is one controlled short pairing, not a repeated estimate across days or
other workloads.

## Decision

Use two independent trainer processes as the default for the next D08-style
two-seed run on this Mac. Keep the per-seed single-run command available and
inspect memory pressure and total wall time on longer runs. A third concurrent
trainer has not been benchmarked. S02 (`SubprocVecEnv`) and S03 (GPU) remain
benchmark-only follow-ups; parallel/decoupled evaluation remains deferred.
