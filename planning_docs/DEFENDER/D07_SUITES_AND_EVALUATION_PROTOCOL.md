# D07: defended and non-defended suites

Status: implemented, 2026-10-20. No defended training or checkpoint evaluation was started.

## Frozen scenario design

The seeded generator `rl.defended_suite` produced 60 plains-only, single-warrior-defender cases (36 train, 12 validation, 12 test). Each has 3–6 warrior attackers, a defender exactly two hexes from the city, and a distinct scenario/policy seed. The three scripts are balanced: 12 of each in training, 4 of each in each evaluation split. Train, validation, and test use disjoint map-shape/attacker-count designs, layout seeds, policy seeds, and attacker/defender start geometries. The generator rejects a layout unless a bounded legal-action controller captures the city against its assigned script. Every accepted attacker-plus-hidden-defender trace is replayed and digest-checked. The acceptance audit found 22 garrison-city-attack cases, including all 20 defensive-script cases. These witnesses establish feasibility, not that PPO will learn those routes.

The generated artifacts are in `outputs/rl/defended-d07-suite-v1-20261020/` (ignored by Git): `suite.json`, `witnesses.json`, `audit.json`, `regression.json`, `validation_bank.json`, and `test_bank.json`. Suite digest: `e784b86ab43c2636c644d74e574003531fbe467d01122f4a294c7b8bb0b65035`. Rebuild from the repo root into a **new** directory with:

```sh
uv run --locked python -m rl.defended_suite \
  --output outputs/rl/defended-d07-regenerated \
  --ea08-suite outputs/rl/ea08-variable-plain-proposal-20261020/suite.json
```

The `DefendedSuite.load` default verifies every witness. `verify_regression_manifest` checks the EA08 source digest and exact split IDs. `validate_bank` rebuilds and compares the locked bank from its deterministic seed protocol.

## Episode selection and evaluation

`DefendedMixtureEnv(defended_suite, ea08_suite, split="train")` is an entity-attention-compatible Gymnasium environment. It samples **75% defended, 20% existing EA08 open-placement, 5% canonical** episodes. The defended component is uniform over the 36 train cases, so all three scripts have equal expected exposure. It never samples validation or test cases. `reset(seed=...)` initializes a reproducible sampler; subsequent `reset()` calls advance it. Defender actions remain hidden inside attacker EndTurn transitions, as in D05. D08 should attach this environment to the D06-audited checkpoint without resetting model/optimizer state, and record both suite digests and the 75/20/5 mixture in its new run manifest.

For fixed evaluation, construct the environment with `split="validation"` or `"test"`, then use `reset(options={"family": "defended"|"ea08"|"canonical", "case_id": ...})`. A requested defended/EA08 ID must belong to that split. The locked validation bank has 35 distinct setups × deterministic/stochastic = **70 episodes**: 12 defended, 22 EA08, 1 canonical. The test bank has 32 × 2 = **64 episodes**: 12 defended, 19 EA08, 1 canonical. `rl.defended_evaluate.evaluate_bank` reports capture, turn/action count, attacker elimination, turn-limit and garrison-stalemate counts, invalid actions, and strata by family, board shape, attacker count, defender script, and defender kind. It disallows the test bank unless `allow_test=True`; use validation for checkpoint selection, then test only a finalized candidate. There is no archer-defender stratum yet; D08 adds that only after the warrior gate.

The older 115-action baseline is historical and is not applied to these entity-model banks. The active evaluator uses the 1,000-attacker-action safety limit, while the engine's 20-turn outcome remains the gameplay limit. The non-defended EA08 and canonical cases retain the existing reward contract. No reward or schema change was made for D07.

## D08 handoff

The generated suite and sampler are ready for a bounded warrior pilot. D08 still needs to wire the sampler and locked-bank evaluator into the checkpoint-continuation training CLI, freeze per-policy and retention gates, choose validation intervals, and run training. Record D06 parent checkpoint hashes and exact optimizer continuation, but do not claim the EA08 rollout/RNG stream resumes bit-for-bit.
