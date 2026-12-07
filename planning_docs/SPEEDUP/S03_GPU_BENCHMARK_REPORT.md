# S03 — CPU versus MPS benchmark

Completed 2026-10-21. The bounded `rl.speedup_benchmark` harness loads a
disposable copy of the completed D08 seed-0 checkpoint on CPU or Apple's MPS
device. Both modes use the real D08 training mixture, four `DummyVecEnv`
environments, 1,024 actions per PPO rollout, batch size 64, ten PPO epochs,
and one CPU PyTorch thread. The harness synchronizes MPS before reading each
phase timer. All trials ran alone under `caffeinate -i`; raw reports are in
ignored `outputs/rl/s03-benchmark-20261021/`.

MPS is built into the installed PyTorch but is unavailable inside this task's
filesystem sandbox. The MPS trials therefore ran with Metal device access
outside the sandbox. A matching CPU control was run with the same access;
its result closely matched the ordinary CPU benchmark. No production trainer
or checkpoint was changed.

| Measured workload | CPU | MPS | Result |
| --- | ---: | ---: | --- |
| One warm-up + one timed cycle, equal device access | 52.19 s; 19.62 actions/s | 39.52 s; 25.91 actions/s | MPS 24.3% less timed wall time |
| One warm-up + two timed cycles | 104.42 s; 19.61 actions/s | 79.71 s; 25.69 actions/s | MPS 23.7% less timed wall time |
| Rollout collection per cycle | about 4.9 s | about 11.7 s | MPS slower for small inference calls |
| PPO update per cycle | about 47.3 s | about 28.0 s | MPS faster for minibatch training |
| Model load in equal-access one-cycle pair | about 0.4 s | about 0.5 s | Small difference |
| Parent-process peak resident memory | about 0.7 GB | 1.2–1.4 GB | MPS uses more |

The MPS reports observed about 1.15 GB of Metal driver allocation. This and
the parent-process resident-memory figure are different views of unified
memory and should not be added as independent allocations. An additional CPU
run inside the sandbox took 49.14 s for one measured cycle, giving a 19.6%
MPS wall-time reduction against that sample. The repeated small runs therefore
show roughly 20–24% improvement at the current batch size.

Every measured run completed the requested 1,024 or 2,048 actions and ten or
twenty PPO epoch updates. There were zero invalid actions and no nonfinite
parameters or recorded diagnostics. CPU and MPS produced different numerical
policy/optimizer digests, as expected from different computation backends;
these short throughput trials do not establish equal learning quality or
checkpoint-selection behavior. They did not run the 70-episode validation
bank. No larger batch was needed to test whether the current architecture can
benefit from MPS; changing batch size would also change the training
experiment.

Example local command (use a new output path for each trial):

```sh
UV_CACHE_DIR=/tmp/civ-rl-uv-cache caffeinate -i uv run --locked --group rl \
  python -m rl.speedup_benchmark \
  --checkpoint outputs/rl/d08-warrior-pilot-20261020/seed0-resume1/checkpoints/latest.zip \
  --defended-suite outputs/rl/defended-d07-suite-v1-20261020/suite.json \
  --ea08-suite outputs/rl/ea08-variable-plain-proposal-20261020/suite.json \
  --seed 0 --vector dummy --device mps \
  --warmup-rollouts 1 --timed-rollouts 2 \
  --output outputs/rl/NEW-BENCHMARK/mps.json
```

## Decision

MPS is worth a separate production-support proposal: it repeatedly shortens
the current D08 training cycle even though rollout inference slows down.
This ticket stops at the benchmark. Keep the CPU D08 runner as it is until a
separate implementation can address device selection, checkpoint/resume
behavior, validation, memory, and learning outcomes on longer runs.
