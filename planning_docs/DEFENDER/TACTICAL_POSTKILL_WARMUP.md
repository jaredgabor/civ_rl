# Post-kill warm-up continuation

This is a **new imitation-only run** from a seed's selected decision-warm-up
checkpoint. It does not alter the earlier run or start PPO. Seed 1 used its
decision warm-up's selected checkpoint (update 960); seed 0 should use its own
selected checkpoint after its decision warm-up completes.

The new batch mixture reserves 10% each for heal, finish, concentrate-city,
opening defender attack, and second defender attack. The remaining 50% is
split into recovery EndTurns (20%), the first city attack after recovery
(10%), subsequent city attacks (15%), and pauses between assault rounds (5%).
In seed 1's selected parent checkpoint, recovery was 20/20 deterministic,
while only 6/20 held-out cases began the city assault at full HP.

The continuation evaluates every 64 updates, up to 512 updates. Reports add
`continuation.recover`, `continuation.ready_attack`, and
`continuation.second_city_attack` to opening/follow-up, full captures against
both defender scripts, and retention on the three earlier tactics. The gate
requires at least 19/20 deterministic on each continuation decision, the
earlier opening/follow-up and retention gates, and at least 15/20 full captures
in both policy modes against each script. Two consecutive gated evaluations
stop the run. The test split remains unopened.

From the repository root, paste the command for the seed you just completed
into a terminal. For seed 0:

```sh
uv run --locked --group rl python -m rl.tactical_warmup_train --phase postkill --seed 0 --checkpoint outputs/rl/tactical-decision-warmup/seed0/checkpoints/selected.zip --suite training_resources/tactical_city_attack/suite-v4.json --witnesses training_resources/tactical_city_attack/train-witnesses-v4.json --output outputs/rl/tactical-postkill-warmup/seed0 --device mps --updates 512 --eval-every 64 --learning-rate 0.00002
```

For reference, seed 1 was run with:

```sh
uv run --locked --group rl python -m rl.tactical_warmup_train --phase postkill --seed 1 --checkpoint outputs/rl/tactical-decision-warmup/seed1/checkpoints/selected.zip --suite training_resources/tactical_city_attack/suite-v4.json --witnesses training_resources/tactical_city_attack/train-witnesses-v4.json --output outputs/rl/tactical-postkill-warmup/seed1 --device mps --updates 512 --eval-every 64 --learning-rate 0.00002
```

Inspect the matching seed's `outputs/rl/tactical-postkill-warmup/seedN/manifest.json`
for `status`, `selected_score`, and `history`. The detailed reports are in
`validation/update-XXXX.json`; `checkpoints/selected.zip` is the selected
checkpoint. If status is `needs_review`, do not start PPO from it. If it is
`ready_for_ppo_probe`, review the reports and then consider only a short PPO
transfer probe before a longer run.
