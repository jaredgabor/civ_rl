# Civ-RL

Civ-RL is a Civilization-inspired hex-grid simulator for studying reinforcement learning. The first task is small enough to inspect move by move: two warriors and a slinger have 20 turns to capture a passive, wall-less city. From there, the experiments change where units start, add terrain and defenders, and train agents against other learned policies.

Three independently trained agents each captured the city on at least **187 of 192 unseen open layouts**. Terrain made the same goal much harder. The later experiments ask a different question: when both armies choose their own moves, can an agent exploit an opportunity or defend an objective? [Open-map results](planning_docs/STEP1/STEP1_PLACEMENT_RESULTS_AND_HANDOFF.md) · [Terrain results](planning_docs/STEP2/STEP2_TERRAIN_RESULTS_AND_HANDOFF.md)

## Replay a siege

From the repository root, use [uv](https://docs.astral.sh/uv/) and Python 3.13. This example runs on CPU with the base dependencies. The moves come from a built-in script, so you can inspect a complete game without downloading model weights.

```sh
mkdir -p outputs/demo
uv run --locked python -m replay.cli --trace initial-victory \
  --save-record outputs/demo/victory.json \
  --frame 0:outputs/demo/opening.png \
  --frame 12:outputs/demo/capture.png
```

Compare the two PNGs. On turn 3, a warrior occupies the city and its hit points reach zero. The terminal shows the moves and combat events between the frames. To replay the saved actions and verify the state transitions, run:

```sh
uv run --locked python -m replay.cli --input outputs/demo/victory.json
```

## What the agents learned

| Experiment | Observed result |
| --- | --- |
| Unseen starting positions | On the same 192 held-out 6×6 layouts, the three policies captured **191, 187 and 187** cities using their highest-scoring legal action at each step. Each corresponding untrained policy captured zero. [Placement benchmark](planning_docs/STEP1/STEP1_PLACEMENT_RESULTS_AND_HANDOFF.md) |
| Hills, mountains and rivers | In the first terrain experiment, deterministic capture rates were **2.1% and 12.5%** for two training seeds. Both still captured on the original opening. Replays showed two different failures: some armies never reached the city, and others reached it too late to finish. [Terrain benchmark](planning_docs/STEP2/STEP2_TERRAIN_RESULTS_AND_HANDOFF.md) |
| Active defenders | Short tactical scenarios isolated decisions such as when to heal and when to resume attacking. In one validation review, an agent defeated the defender but then repeatedly ended turns at full health. [Tactical experiments](planning_docs/DEFENDER/D09_D11_REWARD_TACTICS_REPORT.md) · [Replay findings](planning_docs/IMPLEMENTATION_PROGRESS.md) |
| Three versus three | Two policies scored **99.35% and 99.22%** against scripts on the 24-layout open validation bank, with a draw worth half a win. In a later frozen-opponent pilot, all **768** games in the final checkpoint/parent evaluation reached the deadline. Equal armies can reasonably draw. The match result alone cannot tell whether a player missed a winning move. [Scripted evaluation](planning_docs/SELF_PLAY/SP07_SCRIPTED_ASSESSMENT.md) · [Self-play pilot](planning_docs/IMPLEMENTATION_PROGRESS.md) |

**Latest siege experiment.** Three attackers must capture a city from two defenders. A seed-0 policy trained on a mixture of terrain sieges and 3v2 elimination games then faced its pre-training checkpoint on 24 siege validation layouts, playing both roles and both initiatives. With deterministic play it won **36/48 as defender** and captured **22/48 as attacker**. With sampled actions those counts were **42/48** and **14/48**. These are repeated matchups on the same layouts against one learned opponent. The follow-up pursuit experiment asks whether the smaller army can keep a unit alive through the deadline. Its implementation is on the [pursuit development revision](https://github.com/jaredgabor/civ_rl/tree/d83486d9942a1a43d8554943d38ce795f363d45b). [Experiment record](planning_docs/IMPLEMENTATION_PROGRESS.md#terrain-siege-evaluation)

## How the pieces fit together

- **Simulation.** The engine owns movement, terrain costs, combat, legal actions and victory conditions. A player may interleave actions across eligible units before ending the turn. Gymnasium, policy inference and rendering sit outside the engine. [Game loop](engine/game.py) · [Match objectives](engine/matches.py)
- **Policy.** The original policy uses a fixed observation and 115 action slots. Later policies represent tiles, units and cities as entities, use attention to relate them, and score candidate moves. The legal-action mask restricts each decision to moves available in the current position. [Original environment](rl/env.py) · [Entity network](rl/entity_network.py)
- **Training and evaluation.** The match trainer uses Proximal Policy Optimization (PPO). It can sample a scripted opponent or a saved policy whose weights stay fixed for the episode. Paired evaluation swaps sides and initiative so that a favorable starting role is visible in the results. [Trainer](rl/match_train.py) · [Opponent pool](rl/match_pool.py) · [Paired evaluator](rl/match_payoff.py)
- **Replay.** The recorder saves the initial scenario and action sequence. The player reconstructs the game, and the headless renderer turns a snapshot into a PNG. [Replay code](replay/record.py) · [Renderer](render/debug_renderer.py)

## Run an RL baseline or check the engine

The optional `rl` dependency group adds Gymnasium, PyTorch and SB3-Contrib. Run the scripted reference through the Gymnasium environment to see the evaluation metrics, or substitute `--baseline random` to sample legal moves.

```sh
uv run --locked --group rl python -m rl.evaluate --baseline scripted
uv run --locked pytest -q tests/test_replay.py
```

The replay and scripted evaluation above work from a checkout. Some later training commands also require the separately maintained `training_resources/` scenario banks and a parent checkpoint from an earlier run. The banks are outside this branch’s tracked files. Generated checkpoints, episode logs and rendered frames live under the Git-ignored `outputs/` directory. The linked experiment reports preserve the benchmark definitions, evaluation protocols and results.
