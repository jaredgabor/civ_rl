# Decision-focused tactical warm-up

This command trains **imitation only** from each seed's passed stage-2
`concentrate_city` checkpoint. It never starts PPO. The two seeds must use
separate output directories. The v4 validation split selects checkpoints;
the test split remains untouched.

The loader verifies every training witness. For concentrate-defender, the
batch reserves 28% of examples for opening defender attacks, 28% for the
second hit, and 14% for later completion. The remaining 30% rehearses heal,
finish, and concentrate-city equally. If swapping the first two attackers
still captures under both defender scripts, either opening attack is an
accepted label. Thus the objective is probability assigned to the set of
verified actions, not one arbitrary unit ordering.

Every 64 updates (and at the 1,024-update cap), the trainer saves `latest.zip`
and evaluates 20 held-out validation maps per tactic in both sampling modes.
It also tests the opening attack on all 20 concentrate-defender maps and the
second hit after each of the two teacher first-hit branches (40 states).
It stops early after two consecutive checks with:

- at least 19/20 deterministic correct openings and 38/40 deterministic
  second hits;
- at least 19/20 captures in both sampling modes on every earlier tactic;
- at least 15/20 captures in both sampling modes against each defender script.

The 15/20 capture threshold is a provisional **PPO handoff** gate, not the
final tactical objective. If the gate is not reached, the manifest says
`needs_review` and PPO should not be started. Review per-update reports in
`validation/update-XXXX.json`, especially `decisions`, `counts`, and
`gate_passed`; `manifest.json` contains the selected checkpoint receipt.
The selected warm-up checkpoint is
`checkpoints/selected.zip`. A gated checkpoint can later be passed as the
source to `rl.tactical_defender_train`, with `--warmup-updates 0`, for a short
PPO transfer probe. Imitation has its own optimizer; the checkpoint's PPO
optimizer moments are cleared for that handoff. Do not start the long PPO run
before the short probe is reviewed.

From the repository root, run either command below in a terminal. Each is a
single command (no shared shell variables or script file needed):

```sh
uv run --locked --group rl python -m rl.tactical_warmup_train --seed 0 --checkpoint outputs/rl/tactical-curriculum-v4-20261023/seed0/stage-2-concentrate_city/checkpoints/latest.zip --suite training_resources/tactical_city_attack/suite-v4.json --witnesses training_resources/tactical_city_attack/train-witnesses-v4.json --output outputs/rl/tactical-decision-warmup/seed0 --device mps
```

```sh
uv run --locked --group rl python -m rl.tactical_warmup_train --seed 1 --checkpoint outputs/rl/tactical-curriculum-v4-20261023/seed1/stage-2-concentrate_city/checkpoints/latest.zip --suite training_resources/tactical_city_attack/suite-v4.json --witnesses training_resources/tactical_city_attack/train-witnesses-v4.json --output outputs/rl/tactical-decision-warmup/seed1 --device mps
```

Run outputs must be new directories. The seed-0 and seed-1 commands may run
concurrently, but they share the Mac GPU; sequential execution may be faster
if MPS becomes memory- or bandwidth-limited.
