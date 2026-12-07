# SP08 frozen-opponent integration assessment

The frozen policy interface, snapshot pool, bounded CPU cache, episode-level
50/30/20 pool sampling, training manifest pinning, and paired payoff reporting
are implemented. The seed-0 and seed-1 smoke pools use each lineage's selected
SP07 terrain checkpoint as `current` and its selected SP06 3v3 checkpoint as
the historical `anchor`. They live under the ignored
`outputs/rl/sp08-integration-smoke-20261026/` directory.

A seed-0 CPU/subprocess integration run completed one 256-decision PPO rollout.
Seven completed training matches contributed 598 engine actions; six used
frozen policy opponents and one used a script. The source checkpoint, pool
manifest, and frozen snapshot hashes matched their recorded digests after the
run. The selected checkpoint was evaluated against the ordinary script bank;
its 1.0 score uses only one validation layout and is not a self-play result.

The first paired payoff check of seed 0 versus its historical anchor produced
32/32 deadline draws. A separate seed-0 versus seed-1 check on four fixed 3v3
layouts produced **127 deadline draws and one elimination win in 128 matches**.
All four deterministic ordered pairs drew 16/16. The stochastic seed-1 self
pair had one win and 15 draws; the other three ordered pairs drew 16/16.
No action guard fired. These results show that high win rates against active
scripts do not yet imply useful games against each other. Inspect whether
both policies repeatedly EndTurn or avoid engagement before SP09's longer
training block; keep scripts in the opponent mixture so engagement pressure
remains present. The four-layout check is a diagnostic, not a final-bank claim.

The reserved fresh test bank was not created or used. The 3v1 survivor mode
remains outside the initial pool curriculum. Commands and report paths are in
`training_resources/general_combat/SP08_FROZEN_POOL.md`.
