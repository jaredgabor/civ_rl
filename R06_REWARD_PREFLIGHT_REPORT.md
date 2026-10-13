# R06 reward v2 implementation preflight

Completed 2026-10-13. This report covers reward implementation and a bounded
1,024-action training smoke. It does not cover the matched 249,856-action
v2/legacy pilots or three-seed confirmation.

The default `turn-damage-v2` preset rewards capture on earlier turns, uses
actions as a smaller success tie-breaker, gives turn-limit partial credit from
the city's final HP, and compensates terminal task rewards for PPO's per-action
discount. The optional `legacy` preset retains the original +1/-1 task reward
for a matched control. Both presets use the same 36-value observation, including
accepted action count/140, and unchanged 115-action mask/engine rules.

Focused tests exercised the win/failure ordering, final HP after healing,
same-turn action preference, equal discounted value for legal 20- and
140-action undamaged timeouts, potential telescoping, masked integration, and
matching initial weights/actions across reward presets. The full RL-enabled
suite passed **227 tests**, with Ruff lint and format checks passing. The
historical comparison reader reproduced the saved pilot's final **0/50**
validation captures and **139.88** actions/game without loading its
incompatible 35-feature checkpoint.

The v2 preflight trained for **1,024 actions**, completed ten optimizer
updates and eight episodes, recorded zero invalid requests, and reloaded its
latest checkpoint in a fresh process. Its latest stochastic validation had
0/50 captures, mean final city HP 91.8, and 104.94 actions/game. A fresh-process
deterministic rollout timed out at 140 actions: 120 moves, 20 EndTurns, no
attacks. This is a harness check, not evidence that learning succeeded or
failed. The original v1 pilot reached 249,856 actions, so its final checkpoint
is not a budget-matched comparison with this smoke.

All generated artifacts are ignored by Git and stored under
`outputs/rl/r06-seed0-20261013/`:

- `reward-v2-preflight-1024/`: manifest, checkpoints, episode CSV, optimizer
  logs, validation reports, and replay sidecars.
- `reward-v2-preflight-1024-reload/`: fresh-process deterministic evaluation.
- `reward-v2-comparison-preflight-final/`: comparison JSON, Markdown, and PNG
  curves against the original pilot. Only step 0 is an exact checkpoint match;
  other steps are explicitly listed as unmatched.
- `experiment.json`: original pilot plus the 1,024 training actions and
  standalone preflight evaluation/report wall time. Total training actions
  charged so far: **250,880** of 3,000,000.

Exact commands used:

```sh
uv run --locked --group rl python -m rl.train --seed 0 --steps 1024 --eval-every 25000 --reward-preset turn-damage-v2 --experiment-root outputs/rl/r06-seed0-20261013 --stage reward-preflight --output outputs/rl/r06-seed0-20261013/reward-v2-preflight-1024
uv run --locked --group rl python -m rl.evaluate --model outputs/rl/r06-seed0-20261013/reward-v2-preflight-1024/checkpoints/latest.zip --mode deterministic --bank smoke --output outputs/rl/r06-seed0-20261013/reward-v2-preflight-1024-reload --experiment-root outputs/rl/r06-seed0-20261013
uv run --locked --group rl python -m rl.compare --run historic-v1:0:outputs/rl/r06-seed0-20261013/smoke-10000 --run historic-v1:0:outputs/rl/r06-seed0-20261013/pilot-continue-to-250k --run reward-v2-smoke:0:outputs/rl/r06-seed0-20261013/reward-v2-preflight-1024 --output outputs/rl/r06-seed0-20261013/reward-v2-comparison-preflight-final --experiment-root outputs/rl/r06-seed0-20261013
```

Next experiment stage is the fresh v2 seed-0 10,000-action check and
249,856-action pilot, followed by the matched `legacy` control at the same
36-feature observation and budget. The plan's review boundary is after those
two pilots; no 200-episode final bank has been used.
