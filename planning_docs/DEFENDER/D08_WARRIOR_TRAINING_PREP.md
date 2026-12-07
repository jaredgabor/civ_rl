# D08 warrior-pilot training preparation

Status: runnable seed-0/seed-1 entry point and bounded integration smoke, 2026-10-20. The requested pilot runs have **not** been started.

`rl.defended_train` continues each seed's selected EA08 entity-attention checkpoint with policy weights and populated optimizer state intact. It trains only on D07's 75% warrior-defended / 20% EA08 / 5% canonical mixture. It verifies the D07 capture witnesses, EA08 regression manifest, and locked validation bank before creating an output directory. It does not read the D07 test bank. Its selected checkpoint is chosen from validation only; `latest.zip` can resume a partial run, while `selected.zip` preserves the best validation checkpoint. PPO metrics go to `logs/`; each validation prints a compact progress line and saves a full JSON report.

Pilot review gates are frozen before training: at least 3/4 captures for **each** defender script in each deterministic/stochastic mode, at least 85% capture on EA08 validation in each mode, and canonical capture in both modes. These are pilot screening thresholds, not a claim of statistical confidence: each defended-policy validation stratum contains only four maps. Checkpoint selection requires EA08 retention first, then ranks the weakest defended-policy performance and remaining capture rates. The 20-turn gameplay limit and 1,000-action evaluator safety limit are unchanged.

`--steps` means additional training after the supplied checkpoint. For an interrupted run, resume from its `checkpoints/latest.zip` into a **new** output directory. The runner verifies the checkpoint against its saved step and validation receipt, and leaves the interrupted run intact. Counts round to the 1,024-action PPO rollout boundary.

The suggested first pilot is 249,856 new attacker decisions per seed, with validation every 35,840 decisions and a 10,800-second wall-time cap per run. All action counts are multiples of the 1,024-decision PPO rollout. Run the two seeds sequentially on this Mac to avoid CPU contention. Outputs go to separate, previously nonexistent directories. A time-capped run remains resumable from `checkpoints/latest.zip`; review `manifest.json` for actual `trained_steps` before deciding how much to add.

Seed 0 source: `outputs/rl/ea08-variable-training-20261020/seed0-retry2/pilot/checkpoints/selected.zip` (step 403,456). Seed 1 source: `outputs/rl/ea08-seed1-curriculum-20261020/ea08/pilot/checkpoints/selected.zip` (step 512,000). Both passed read-only preflight, including identical policy/optimizer state after environment attachment. A separate 1,024-action seed-0 integration smoke under `outputs/rl/d08-runner-integration-smoke-20261020/` completed, saved initial/latest/selected checkpoints and a validation report, and passed a read-only resume preflight. It is **not** the user's seed-0 pilot and should not be used as that pilot's parent.

From the repository root, run seed 0 and then seed 1:

```sh
uv run --locked --group rl python -m rl.defended_train \
  --seed 0 \
  --checkpoint outputs/rl/ea08-variable-training-20261020/seed0-retry2/pilot/checkpoints/selected.zip \
  --defended-suite outputs/rl/defended-d07-suite-v1-20261020/suite.json \
  --ea08-suite outputs/rl/ea08-variable-plain-proposal-20261020/suite.json \
  --steps 249856 --eval-every 35840 --max-seconds 10800 \
  --output outputs/rl/d08-warrior-pilot-20261020/seed0

uv run --locked --group rl python -m rl.defended_train \
  --seed 1 \
  --checkpoint outputs/rl/ea08-seed1-curriculum-20261020/ea08/pilot/checkpoints/selected.zip \
  --defended-suite outputs/rl/defended-d07-suite-v1-20261020/suite.json \
  --ea08-suite outputs/rl/ea08-variable-plain-proposal-20261020/suite.json \
  --steps 249856 --eval-every 35840 --max-seconds 10800 \
  --output outputs/rl/d08-warrior-pilot-20261020/seed1
```
