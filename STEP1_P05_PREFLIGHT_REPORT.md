# Step 1 P05 preflight and budget review

Status: P02–P05 implemented and validated. **Stop here for review before P06
substantial placement training.** The accepted suite is
`7202ad769defe1cec856b88df3ae6d365f40082000351253521dbf0ecc71f098`.
All runs below use only the training and validation placements, never the
reserved final split. Artifacts are under ignored
`outputs/rl/step1-p05-preflight-20261013/`; the suite remains under
`outputs/rl/step1-p01-placements-v1-proposal/` and can be regenerated from its
recorded seed.

## Contract and implementation

The engine, rewards, 36 observed features, and 115 action IDs are unchanged.
The versioned environment spec selects canonical, an explicit fixed suite case,
or a train-only pool with 10% canonical episodes. It pins the accepted suite
digest. Training workers have independent layout and engine RNG streams and
fresh games per reset. Fixed evaluation cases specify layout, engine seed, and
action-sampling seed; the validation and reserved final banks are distinct.
The 36-feature historical checkpoint remains loadable for read-only transfer.

Checkpoint selection first checks deterministic canonical capture and at
least 90% stochastic canonical captures. It then ranks deterministic and
stochastic placement capture rates, followed by successful capture turn and
action count. Exact ties retain the earlier checkpoint. The smoke checkpoint
does **not** pass the canonical gate, so its selection is not evidence of
readiness for a final run.

## Full validation-bank baseline results

| Policy | Placement deterministic | Placement stochastic | Canonical deterministic | Canonical stochastic |
| --- | ---: | ---: | ---: | ---: |
| Uniform random legal | n/a | 0/192 | n/a | 0/50 |
| Untrained seed-0 network | 0/96 | 0/192 | 0/1 | 0/50 |
| Verified reference controller | 96/96 | 192/192 | 1/1 | 50/50 |
| Frozen R06 v2 seed-0 checkpoint, zero-shot | 2/96 | 50/192 | 1/1 | 50/50 |

The reference result verifies feasibility, not learnability or optimal play.
The frozen checkpoint's 26.0% stochastic placement capture rate is a useful
transfer baseline, but it falls far short of robust generalization. Random
has no deterministic policy, so its reports contain stochastic cases only.
Each full placement report records capture outcomes by distance, direction,
edge start, and city location; uncertainty resamples layouts as clusters.

## Bounded real-suite smoke

Seed 0 trained from scratch for 10,240 actions (10 complete 1,024-action
rollouts). It made 100 optimizer updates, finished 89 episodes, and made zero
illegal requests. Initial validation captured 0/96 deterministic and 0/192
stochastic placement cases. At step 10,240 the latest checkpoint captured
1/96 deterministic and 13/192 stochastic placement cases, but only 0/1
deterministic and 12/50 stochastic canonical cases. This is a plumbing and
learning-update smoke, **not** a successful policy or a performance claim.
The latest checkpoint was reloaded in a fresh process and independently
repeated 1/96 deterministic placement wins and 0/1 deterministic canonical
wins. Its parameters changed from initialization and remained finite.

All 89 logged episode rows carried the accepted digest; 83 were train-split
layouts and 6 were canonical, with no held-out split. There were 75 distinct
layout IDs including canonical. Maximum episode length was 132, below the
140-action bound. Maximum absolute error in discounted task return versus
terminal outcome score was `2.3e-16`; discounted shaping versus zero was
`1.7e-16`; logged returns and scores were finite. Vector auto-reset tests
confirm that terminal `info` and `terminal_observation` retain the ending
layout even when the worker has already reset to another one. Representative
success/failure replays were also verified in a fresh process without loading
the suite file.

## Measured cost and proposed budget revision

The separate Step 1 ledger charged 10,240 training actions and 285.0 seconds
through this preflight, including baselines, smoke, and reload checks. The
smoke itself took 120.7 seconds: 14.4 seconds for training and 106.1 seconds
for two full validation checkpoints, or about 53.0 seconds/checkpoint.
Training throughput was about 711 actions/second excluding validation.

At those measured rates, three approximately 990k-action seeds would need
about 4,180 seconds of training and roughly 3,340 seconds for 63 validation
checkpoints at approximately 50k-action spacing. The already-charged preflight
adds 285 seconds; three reserved final banks extrapolate to roughly 600 more
seconds. Segmented continuations, checkpoint I/O, and hardware variation add
further overhead. The sum exceeds the proposed 7,200-second cap even before
contingency. The 3,000,000-action cap itself is adequate if staged targets
are rounded: three seeds at 990,208 actions plus this 10,240-action smoke
consume 2,980,864 actions, leaving 19,136 for restarts or extra smoke.

**Recommendation for review:** keep the 3,000,000-action cap and full
validation/final case banks, but raise the Step 1 wall-time cap to **10,800
seconds (three hours)** before P06. Preserve all preflight charges; do not
reset the ledger or quietly reduce case coverage. The existing ledger records
the original 7,200-second limit and should be migrated only after approval.
If the cap must remain two hours, we should agree on a lower training-action
target or a less frequent checkpoint schedule *before* the experiment and
record that as a revised protocol.

## Validation and reproducibility

- Focused P02/P03/P04 tests: 3/5/2 passed; full RL-enabled suite after P04:
  246 passed. Ruff lint/format and diff checks passed.
- The baseline CLI, training CLI, and fresh-process reload all used
  `uv run --locked --group rl`. Their manifests and reports include the
  environment/suite identity, case-bank version and digest, contract versions,
  reward settings, provenance, and digest-linked replay sidecars.
- The original R06 experiment ledger and reserved original final bank were
  untouched. Step 1's reserved placement final bank was not evaluated.

For a small placement evaluation after review:

```sh
uv run --locked --group rl python -m rl.placement_evaluate \
  --suite outputs/rl/step1-p01-placements-v1-proposal/suite.json \
  --bank placement_validation --mode deterministic \
  --model outputs/rl/step1-p05-preflight-20261013/smoke-10240/checkpoints/latest.zip \
  --output outputs/rl/<new-evaluation-directory>
```

The next decision is whether to approve the three-hour wall-time cap (with
the same action cap and case banks) or choose a smaller/fewer-checkpoint
P06 experiment. No P06 training has begun.
