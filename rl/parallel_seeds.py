"""Run independent RL training seeds in separate processes."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, sleep

from rl.config import AgentConfig


@dataclass(frozen=True)
class SeedJob:
    seed: int
    command: tuple[str, ...]


def _overlaps(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _jobs_from_args(args: argparse.Namespace, parser: argparse.ArgumentParser):
    rollout = AgentConfig().n_envs * AgentConfig().n_steps
    if not re.fullmatch(r"rl(?:\.[A-Za-z_]\w*)+", args.trainer_module):
        parser.error("--trainer-module must be an rl package module")
    if (
        args.trainer_module == "rl.defended_train"
        and args.parent_option != "checkpoint"
    ):
        parser.error("D08 requires --parent-option checkpoint")
    if args.shared_args is None:
        if args.trainer_module != "rl.defended_train":
            parser.error("other trainers require shared arguments after --")
        if args.steps is None or args.steps <= 0 or args.steps % rollout:
            parser.error(f"--steps must be a positive multiple of {rollout}")
        if args.eval_every <= 0 or args.eval_every % rollout:
            parser.error(f"--eval-every must be a positive multiple of {rollout}")
        if not args.defended_suite or not args.ea08_suite:
            parser.error("D08 requires --defended-suite and --ea08-suite")
        if not args.defended_suite.is_file() or not args.ea08_suite.is_file():
            parser.error("both suite paths must be existing files")
        shared_args = [
            "--defended-suite",
            str(args.defended_suite.resolve()),
            "--ea08-suite",
            str(args.ea08_suite.resolve()),
            "--steps",
            str(args.steps),
            "--eval-every",
            str(args.eval_every),
        ]
        if args.max_seconds is not None:
            shared_args.extend(("--max-seconds", str(args.max_seconds)))
    else:
        if (
            any(
                value is not None
                for value in (args.steps, args.defended_suite, args.ea08_suite)
            )
            or args.max_seconds is not None
            or args.eval_every != 35_840
        ):
            parser.error("put trainer-specific options after --")
        if not args.shared_args:
            parser.error("shared trainer arguments after -- must be nonempty")
        for item in args.shared_args:
            if any(
                item == option or item.startswith(option + "=")
                for option in (
                    "--seed",
                    "--checkpoint",
                    "--resume-from",
                    "--transfer-from",
                    "--output",
                    "--device",
                )
            ):
                parser.error(f"{item} is managed by the launcher")
        shared_args = args.shared_args
    if args.max_concurrent <= 0:
        parser.error("--max-concurrent must be positive")
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error("--max-seconds must be positive")

    log_dir = args.log_dir.resolve()
    if log_dir.exists():
        parser.error(f"log directory already exists: {log_dir}")
    jobs = []
    outputs: list[Path] = []
    seeds: set[int] = set()
    for seed_text, checkpoint_text, output_text in args.run:
        try:
            seed = int(seed_text)
        except ValueError:
            parser.error(f"invalid seed: {seed_text}")
        checkpoint = Path(checkpoint_text).resolve()
        output = Path(output_text).resolve()
        if seed < 0 or seed in seeds:
            parser.error("seeds must be distinct nonnegative integers")
        if not checkpoint.is_file():
            parser.error(f"checkpoint does not exist: {checkpoint}")
        if output.exists():
            parser.error(f"output directory already exists: {output}")
        if _overlaps(output, log_dir) or any(
            _overlaps(output, previous) for previous in outputs
        ):
            parser.error("seed outputs and log directory must be separate")
        seeds.add(seed)
        outputs.append(output)
        command = [
            sys.executable,
            "-m",
            args.trainer_module,
            "--seed",
            str(seed),
            f"--{args.parent_option}",
            str(checkpoint),
            "--output",
            str(output),
        ]
        command.extend(
            item.replace("{seed}", str(seed))
            .replace("{output}", str(output))
            .replace("{checkpoint}", str(checkpoint))
            for item in shared_args
        )
        if args.device is not None:
            command.extend(("--device", args.device))
        jobs.append(SeedJob(seed, tuple(command)))
    return jobs


def _stop_active(active: dict[int, tuple[subprocess.Popen, object, float]]) -> None:
    for process, _, _ in active.values():
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
    for process, handle, _ in active.values():
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        handle.close()


def run_jobs(
    jobs: list[SeedJob],
    log_dir: Path,
    max_concurrent: int,
    *,
    trainer_module: str | None = None,
    requested_device: str | None = None,
) -> dict:
    """Run bounded child processes; leave each trainer's artifacts untouched."""
    if max_concurrent <= 0 or not jobs:
        raise ValueError("jobs and max_concurrent must be positive")
    log_dir.mkdir(parents=True, exist_ok=False)
    active: dict[int, tuple[subprocess.Popen, object, float]] = {}
    results: dict[int, dict] = {}
    pending = iter(jobs)
    started = perf_counter()
    try:
        exhausted = False
        while active or not exhausted:
            while len(active) < max_concurrent and not exhausted:
                job = next(pending, None)
                if job is None:
                    exhausted = True
                    break
                log_path = log_dir / f"seed-{job.seed}.log"
                handle = log_path.open("w")
                try:
                    process = subprocess.Popen(
                        job.command,
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                except OSError as error:
                    handle.write(f"Launch failed: {error}\n")
                    handle.close()
                    results[job.seed] = {
                        "returncode": 127,
                        "elapsed_seconds": 0.0,
                        "log": str(log_path),
                        "command": list(job.command),
                    }
                    continue
                active[job.seed] = (process, handle, perf_counter())
                print(
                    f"seed {job.seed} started (pid {process.pid}); log: {log_path}",
                    flush=True,
                )
            for seed, (process, handle, process_started) in list(active.items()):
                finished_pid, status, usage = os.wait4(process.pid, os.WNOHANG)
                if finished_pid == 0:
                    continue
                returncode = os.waitstatus_to_exitcode(status)
                process.returncode = returncode
                handle.close()
                results[seed] = {
                    "returncode": returncode,
                    "elapsed_seconds": perf_counter() - process_started,
                    "cpu_seconds": usage.ru_utime + usage.ru_stime,
                    "peak_rss_bytes": int(
                        usage.ru_maxrss
                        if platform.system() == "Darwin"
                        else usage.ru_maxrss * 1024
                    ),
                    "log": str(log_dir / f"seed-{seed}.log"),
                    "command": list(
                        next(job.command for job in jobs if job.seed == seed)
                    ),
                }
                del active[seed]
                print(f"seed {seed} exited with status {returncode}", flush=True)
            if active:
                sleep(0.2)
    except (KeyboardInterrupt, SystemExit):
        _stop_active(active)
        raise
    summary = {
        "elapsed_seconds": perf_counter() - started,
        "max_concurrent": max_concurrent,
        "trainer_module": trainer_module,
        "requested_device": requested_device,
        "runs": {str(job.seed): results[job.seed] for job in jobs},
    }
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    shared_args = None
    if "--" in argv:
        boundary = argv.index("--")
        argv, shared_args = argv[:boundary], argv[boundary + 1 :]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        nargs=3,
        action="append",
        required=True,
        metavar=("SEED", "CHECKPOINT", "OUTPUT"),
    )
    parser.add_argument("--trainer-module", default="rl.defended_train")
    parser.add_argument(
        "--parent-option",
        choices=("checkpoint", "resume-from", "transfer-from"),
        default="checkpoint",
        help="trainer option used for each seed's parent checkpoint",
    )
    parser.add_argument("--defended-suite", type=Path)
    parser.add_argument("--ea08-suite", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--eval-every", type=int, default=35_840)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--max-concurrent", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "mps"))
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.shared_args = shared_args
    jobs = _jobs_from_args(args, parser)
    try:
        summary = run_jobs(
            jobs,
            args.log_dir.resolve(),
            args.max_concurrent,
            trainer_module=args.trainer_module,
            requested_device=args.device
            or ("cpu" if args.trainer_module == "rl.defended_train" else None),
        )
    except KeyboardInterrupt:
        print("Interrupted; active seed processes were stopped.", file=sys.stderr)
        return 130
    return 0 if all(row["returncode"] == 0 for row in summary["runs"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
