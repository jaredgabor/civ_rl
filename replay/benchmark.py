"""Render-free, reproducible baseline throughput measurement."""

import argparse
from time import perf_counter

from engine.game import Game
from engine.traces import SCRIPTED_TRACES


def measure(
    episodes: int = 1000, trace_name: str = "initial-victory"
) -> tuple[int, float]:
    if type(episodes) is not int or episodes <= 0:
        raise ValueError("episodes must be a positive integer")
    trace = next((item for item in SCRIPTED_TRACES if item.name == trace_name), None)
    if trace is None:
        raise ValueError(f"unknown trace: {trace_name}")
    started = perf_counter()
    for _ in range(episodes):
        game = Game(trace.scenario)
        for action in trace.actions:
            game.apply(action)
    elapsed = perf_counter() - started
    return episodes * len(trace.actions), elapsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure render-free scripted steps")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument(
        "--trace",
        choices=[trace.name for trace in SCRIPTED_TRACES],
        default="initial-victory",
    )
    args = parser.parse_args(argv)
    try:
        steps, elapsed = measure(args.episodes, args.trace)
    except ValueError as exc:
        parser.error(str(exc))
    print(
        f"{args.trace}: {args.episodes} episodes, {steps} actions, {elapsed:.3f} s, {steps / elapsed:.0f} actions/s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
