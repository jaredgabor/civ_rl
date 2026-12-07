# S02 — `SubprocVecEnv` benchmark

Completed 2026-10-21. The bounded `rl.speedup_benchmark` harness resumes a
disposable copy of the completed D08 seed-0 entity-attention checkpoint and
times the real 75/20/5 defended/plain training environment. It loads each
suite once, uses four environments, 1,024 actions per PPO rollout, batch size
64, ten PPO epochs, and one PyTorch CPU thread. `DummyVecEnv` and
`SubprocVecEnv` receive the same seed and suite objects. All trials ran alone
under `caffeinate -i`; benchmark artifacts are ignored under
`outputs/rl/s02-benchmark-20261021/`.

The harness separates suite load, vector startup, model load, warm-up,
rollout collection, and PPO updates. It records actions per second, parent
and worker peak resident memory, invalid actions, finite PPO diagnostics,
and the final policy/optimizer state digests. Reported subprocess memory is
the sum of each process's peak and is an upper bound, since peaks need not
occur at the same instant.

| Measured workload | `DummyVecEnv` | `SubprocVecEnv` | Subprocess gain |
| --- | ---: | ---: | ---: |
| One warm-up + one timed rollout/update | 52.41 s; 19.54 actions/s | 49.91 s; 20.52 actions/s | 4.8% less timed wall time |
| One warm-up + two timed rollout/updates | 104.42 s; 19.61 actions/s | 100.83 s; 20.31 actions/s | 3.4% less timed wall time |
| Rollout collection per timed cycle | about 4.9 s | about 2.9 s | about 2.0 s saved |
| PPO update per timed cycle | about 47.3 s | about 47.5 s | No useful gain |
| Vector startup | about 0.003 s | about 0.5 s | Subprocesses slower |
| Peak resident memory bound | about 0.7 GB | about 1.6 GB | Subprocesses use more |

All matched runs completed the expected actions and updates with zero invalid
actions and finite parameters/diagnostics. For each matched workload, the
dummy and subprocess runs produced identical final policy and optimizer
digests. A first exploratory pair loaded suites separately inside each
environment; its startup numbers were excluded because production D08 loads
the suites once. The corrected pairs above mirror that production behavior.

Example command (change `--vector` and output name for the paired run):

```sh
UV_CACHE_DIR=/tmp/civ-rl-uv-cache caffeinate -i uv run --locked --group rl \
  python -m rl.speedup_benchmark \
  --checkpoint outputs/rl/d08-warrior-pilot-20261020/seed0-resume1/checkpoints/latest.zip \
  --defended-suite outputs/rl/defended-d07-suite-v1-20261020/suite.json \
  --ea08-suite outputs/rl/ea08-variable-plain-proposal-20261020/suite.json \
  --seed 0 --vector dummy --warmup-rollouts 1 --timed-rollouts 2 \
  --output outputs/rl/NEW-BENCHMARK/dummy.json
```

## Decision

Keep `DummyVecEnv` in the production trainer. Environment collection is only
about 5–9% of a PPO cycle here; moving it to subprocesses saves roughly two
seconds while the update still takes about 47 seconds. The 3–5% overall gain
does not justify additional process memory and production complexity for this
workload. More environment counts were not tested because four subprocesses
did not produce a compelling end-to-end gain. Revisit this only if future
scenarios make environment collection a much larger share of training time.
