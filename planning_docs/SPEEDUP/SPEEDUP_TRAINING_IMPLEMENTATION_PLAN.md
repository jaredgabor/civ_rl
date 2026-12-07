# Training speedup plan

Revised 2026-10-21. The D08 warrior pilot has completed. This plan concerns
execution speed for future entity-attention experiments; it does not change the
game, policy, training distribution, or evaluation criteria.

## Priorities

1. Run independent training seeds concurrently in separate operating-system
   processes. Keep this as a thin layer over the existing single-seed command.
2. Benchmark `SubprocVecEnv` against the current `DummyVecEnv` on representative
   entity-attention training. Decide whether it merits a separate implementation
   effort from the measured result.
3. Benchmark GPU training against the current CPU path. Decide whether device
   support merits a separate implementation effort from the measured result.
4. Add optional MPS support to production training, using the S03 result as the
   reason to implement it.
5. Make the proven two-seed launch procedure the routine entry point for future
   training scenarios, while retaining the single-seed trainer for restarts.

Parallel evaluation and evaluation outside the trainer are deferred. The older
EA07 timing split showed that evaluation was a small part of that workload, and
we have no evidence yet that a worker pool or checkpoint queue would repay its
complexity for D08-style training. Existing synchronous validation and
checkpoint selection remain in place. A later run can record D08 evaluation
time if that decision needs to be revisited.

## Current reference path

The D08 runner already accepts a seed, parent checkpoint, output directory,
step count, and evaluation interval. It uses four `DummyVecEnv` environments,
one PyTorch CPU thread, 1,024 actions per rollout, and synchronous validation.
Each run writes its own checkpoint, manifest, log, and validation artifacts.
The runner requires a new output directory and can resume from a previous
run's `latest.zip` into another new directory. These are sufficient boundaries
for independent seed processes; no campaign database is needed.

The completed D08 runs provide useful workloads, but their elapsed times are
not a controlled serial-versus-concurrent benchmark. Compare approaches using
the same host, source checkpoints, scenarios, per-seed step counts, validation
schedule, and background-load conditions. Keep benchmark outputs separate from
the completed pilot and from any later scientific training campaign.

## S01 — Concurrent independent seeds

Start with two seeds, each using the existing
`uv run --locked --group rl python -m rl.defended_train` entry point and its own
checkpoint and unused output directory. A short checked-in launcher or
documented shell recipe may
start both commands, retain each process's exit status, and point to its log.
Use the single-seed runner's normal manifest, validation, checkpoint selection,
and resume procedure. Avoid a new scheduler, job queue, multi-run budget ledger,
or automatic recovery state machine. If a seed fails, preserve its artifacts
and handle its restart through the existing single-seed path.

Before a longer campaign, compare two short serial runs with the same two runs
started together. Use enough rollouts that model startup does not dominate;
include the normal validation path. Record total time until **both** seeds
finish, each seed's elapsed time and actions per second, peak memory, and CPU
use. Confirm that both manifests, checkpoints, and validation reports are
complete and that neither run reads or writes the other's output. The important
measure is time to obtain both trained seeds: contention may slow each seed
even while reducing total wall time.

Keep two simultaneous trainers as the default only if they materially shorten
total wall time without memory pressure or failed runs. Try a third trainer
only when the experiment needs three seeds and the two-process result leaves
clear headroom. Otherwise retain the single-seed command. No exact budget
reservation or bit-for-bit equivalence framework is required; record the
commands, seeds, parent checkpoints, outputs, and measured times so the
comparison is understandable.

## S02 — `SubprocVecEnv` benchmark

Measure whether moving the environments into worker processes helps the
current entity-attention workload. First compare `DummyVecEnv` and
`SubprocVecEnv` with the same four environments, scenario source, model,
1,024-action rollout, PPO batch size, and epoch count. Run a few warm-up
rollouts and several timed rollout/update cycles. Measure environment startup,
rollout collection, PPO updates, total actions per second, and peak memory.
Repeat the short test and retain the raw samples. If four subprocess
environments show a promising gain, benchmark a small number of other
environment counts while holding the total actions per rollout constant where
the existing configuration permits it.

This benchmark needs only a disposable profiling entry point or temporary
configuration switch. It should exercise the real observation, action-mask,
and scenario-generation path. Check that rollout actions remain valid and PPO
updates produce finite values. Process startup and observation transfer are
part of the measured cost; a faster isolated `env.step()` is insufficient.
Do not build general `SubprocVecEnv` support into the training runner until the
end-to-end result justifies it.

## S03 — GPU benchmark

The current D08 runner loads the model on CPU. Use a bounded profiling run to
compare that CPU path with the host's available accelerator (MPS on this Mac,
if PyTorch reports it available). Keep the same model, scenario workload,
rollout size, minibatch size, and PPO epochs. Time rollout collection and PPO
updates separately: the policy makes many small inference calls during
rollouts, while the optimizer works on minibatches, so either phase could
respond differently to the device change. Include startup, data transfer,
total wall time, memory use, and any unsupported-operation or numerical errors
in the report.

Warm up each device and repeat a few short runs. Compare useful actions per
second and time per PPO update, not just one forward pass. If the current
batch size leaves the accelerator idle, one or two **benchmark-only** batch
configurations may test whether a larger workload changes the answer. Treat
such a comparison separately because batch changes can also affect learning.
Do not add a permanent device option, change production checkpoints, or plan
a GPU migration until the measured end-to-end gain is convincing.

## S04 — GPU/MPS speedup

S03 measured roughly 20–24% less wall time per D08 rollout/update cycle on MPS,
despite slower rollout inference. Add a device option to the production
training entry points and launcher. Resolve the requested device at startup,
check MPS availability when requested, and record the resolved device in each
run manifest so checkpoints and results can be interpreted later. Retain an
explicit CPU choice for machines or operations where MPS is unavailable.

Load or create the policy on the selected device. Keep environment stepping
on CPU, as required by the current engine and vector environments; ensure
observations, action masks, model inference, and PPO optimization reach the
selected device through the library's normal batching path. Inspect the real
rollout and update paths for avoidable CPU/MPS copies, and change only transfers
that are safe with the existing MaskablePPO rollout buffer and action-mask
contract. Do not assume that the environment or rollout storage can simply
move to MPS.

Check all neural-network operations used by the entity-attention policy on
MPS, including masked action scoring, attention, sampling, loss calculation,
and gradients. Make unsupported operations or nonfinite values fail clearly;
handle a specific incompatibility only after identifying it. Verify that
checkpoint save/load and continuation preserve model and optimizer state across
the selected device, and that normal synchronous evaluation, validation, and
checkpoint selection still work. Cover both CPU and MPS paths with focused
checks appropriate to the available device, then run the repository's required
code-ticket checks.

S04 provides the device support needed for future training. Its acceptance is
correct operation and a usable device choice, using the existing S03 throughput
result as motivation. Performance on new scenario families can be assessed
when those scenarios exist; S04 does not require a new scenario-wide benchmark
campaign.

## S05 — Routine concurrent-seed workflow

S01 already supplies the working two-process launcher for D08, so no further
code is needed to run the next D08-style CPU campaign with two seeds. However,
`rl.parallel_seeds` hardcodes `rl.defended_train` and its two suite arguments.
Future scenario trainers would otherwise need their own launch scripts or
manual shell orchestration. Make a small, reusable launcher interface that
passes each seed's checkpoint, output directory, and shared trainer options to
the selected training entry point. Keep distinct-seed and output-path checks,
per-seed logs, exit codes, and the simple two-process default. Prefer a narrow
entry-point/configuration interface over a scheduler or experiment registry.

Document the concurrent command as the normal way to start independent seeds,
with a single-seed command for preflight and recovery. Keep evaluation inside
each trainer. Make the effective process count and device choice visible in the
launch summary. Preserve an explicit `--max-concurrent 1` option; MPS seed
concurrency should be chosen with actual unified-memory headroom in mind,
since S01 measured CPU concurrency only. Exercise the launcher with at least
two seeds and verify independent artifacts, failure reporting, and compatible
checkpoint lineage for the chosen trainer.

## Measurement and decisions

Use lightweight elapsed-time counters for rollout collection, PPO update, and
evaluation in the benchmark harness. The existing EA06 preflight shows the
basic rollout/update timing pattern. A detailed forward-versus-backpropagation
trace is optional and should be added only if PPO updates dominate and the
coarse timings do not reveal which part to optimize. Keep profiler overhead
out of the primary throughput comparison.

For each benchmark, save the exact command/configuration, source checkpoint,
host and device, library versions, run order, raw timings, median, and any
correctness failures. Run CPU baselines and alternatives with no other
training job active. Use fresh output directories. Report total wall time as
well as phase timings; choose an alternative only when the gain is repeatable
and meaningful for a full run. A negative result is a valid outcome and ends
that investigation without further implementation planning.

## Work order and handoff

| Ticket | Deliverable | Decision point |
| --- | --- | --- |
| S01 | Lightweight two-seed launch procedure, short serial/concurrent comparison, and independent output audit | Use two concurrent seeds by default only if total completion time improves materially. |
| S02 | Bounded `DummyVecEnv`/`SubprocVecEnv` benchmark report | Decide whether to draft a separate implementation plan. |
| S03 | Bounded CPU/accelerator benchmark report | Decide whether to draft a separate implementation plan. |
| S04 | Production device selection and MPS-compatible training, continuation, and validation | Future runs can opt into MPS without changing the learning contract. |
| S05 | Reusable, documented concurrent-seed launch path for future trainers | Two independent seeds can be launched routinely without a scenario-specific wrapper. |

S01 is complete; see [the concurrent-seed report](S01_CONCURRENT_SEEDS_REPORT.md).
S02 is complete; see [the subprocess benchmark](S02_SUBPROC_BENCHMARK_REPORT.md).
S03 is complete; see [the CPU/MPS benchmark](S03_GPU_BENCHMARK_REPORT.md).
S04 and S05 are complete; see the
[MPS and concurrent-seed implementation guide](S04_S05_IMPLEMENTATION_REPORT.md).
S01's original D08 command remains supported, and the launcher now accepts
future trainers that share the seed/checkpoint/output command contract.
Implement and assess one change at a time so its effect is clear. For each code
ticket, follow `AGENTS.md`: run focused tests, the full test suite, Ruff lint
and format checks, then record validation and the decision in
`planning_docs/IMPLEMENTATION_PROGRESS.md`. Long benchmarks run outside the
test suite.
