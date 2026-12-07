# D12 training setup — ready for user launch

Implemented 2026-10-22. No PPO training or transfer smoke was run during
setup. New D12 contract tests were added but pytest was not run at the user's
request. Read-only CPU/MPS preflights
confirmed that selected D08 seeds 0 and 1 load with optimizer state intact,
match the frozen suites, fit the unchanged entity observation/action spaces,
and that the D12 environment can reset into both training sources.

`rl.d12_train` continues each seed from its own audited D08 `selected.zip`.
It freezes the experimental `turn-tactics-v1` reward (D09 distance plus D10
unit terms; resolved reward contract 5) without changing policy tensors or
optimizer slots. The episode mixture is 80% of the old D08 training pool and
20% of the 24 D11 tactical training cases. Conditional on D08, the original
75% defended / 20% EA08 / 5% canonical ratios remain; unconditional weights
are 60% / 16% / 4% / 20%. The accepted tactical v2 suite digest is
`49c877fe22892ba6e6e3ee2f48b19c4e03b79137d97e57cc0be2ee493a6102dc`.
The four fixed tactical diagnostics and the frozen D08 validation bank never
enter training. The locked D08 test bank is not read.

At the source step and every requested validation interval, the trainer
records the unchanged D08 bank by defender policy, EA08, and canonical plus
the four fixed tactics in deterministic and stochastic modes. Tactical rows
include first action, city/unit attack counts, first-turn healing choice,
immediate capture, turns, actions, HP, and casualties. A trained checkpoint
is selected only if **all** existing D08 warrior gates pass and total tactical
diagnostic captures exceed that seed's D08 baseline. Among eligible
checkpoints, tactical captures rank first; defended/EA08 rates break ties.
The unchanged parent is retained as the selected fallback if no trained
checkpoint clears both requirements. Reports and checkpoint receipts are
saved under each seed's output directory; interrupted/finished runs may
continue from their own `checkpoints/latest.zip` into a fresh output directory.

The proposed first budget is 249,856 additional attacker decisions per seed,
evaluating every 35,840 decisions. Both numbers are multiples of the 1,024
decision PPO rollout. Each seed is an independent process and uses its own
parent checkpoint, RNG, output, and logs. `--max-concurrent 2 --device mps`
uses two concurrent processes that share the Mac's MPS GPU and unified
memory; it does not pin them to separate GPUs. Two simultaneous MPS training
processes have not been throughput/memory benchmarked, so monitor memory and
per-seed logs early. `caffeinate -i` prevents idle sleep while the command is
running, but do not rely on it to keep a closed MacBook lid awake.

From the repository root, use a new output root:

```sh
caffeinate -i uv run --locked --group rl python -m rl.parallel_seeds \
  --trainer-module rl.d12_train --parent-option checkpoint \
  --max-concurrent 2 --device mps \
  --log-dir outputs/rl/d12-tactical-20261022/launcher-logs \
  --run 0 outputs/rl/d08-warrior-pilot-20261020/seed0-resume1/checkpoints/selected.zip outputs/rl/d12-tactical-20261022/seed0 \
  --run 1 outputs/rl/d08-warrior-pilot-20261020/seed1/checkpoints/selected.zip outputs/rl/d12-tactical-20261022/seed1 \
  -- --defended-suite outputs/rl/defended-d07-suite-v1-20261020/suite.json \
  --ea08-suite outputs/rl/ea08-variable-plain-proposal-20261020/suite.json \
  --tactical-suite outputs/rl/d11-tactical-suite-v2-20261022.json \
  --steps 249856 --eval-every 35840
```

Monitor `launcher-logs/seed-0.log`, `launcher-logs/seed-1.log`, each seed's
`manifest.json`, `validation/`, and `selection.json`. The launcher writes
`launcher-logs/summary.json` with exit codes. If rerunning, choose a fresh
output root; the command deliberately refuses to overwrite existing runs.

Remaining validation: The user-requested full test suite and a training smoke
were not run. Review the initial source-step validation and first trained
checkpoint before interpreting later training results or opening the locked
test bank. D12 learning outcomes remain unmeasured.
