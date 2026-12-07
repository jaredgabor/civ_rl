"""Headless replay inspection: python -m replay.cli --trace initial-victory."""

import argparse
from pathlib import Path

from debug.formatting import format_action, format_event, format_snapshot
from engine.traces import SCRIPTED_TRACES, play_trace
from replay.record import ReplayPlayer, load_record, record_game


def _frame_request(value: str) -> tuple[int, Path]:
    index_text, separator, path_text = value.partition(":")
    if not separator or not index_text.isdecimal() or not path_text:
        raise argparse.ArgumentTypeError("frame must be INDEX:PATH.png")
    path = Path(path_text)
    if path.suffix.lower() != ".png":
        raise argparse.ArgumentTypeError("frame path must end in .png")
    return int(index_text), path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify and inspect a Civ-RL replay")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="load and verify a JSON replay")
    source.add_argument("--trace", choices=[trace.name for trace in SCRIPTED_TRACES])
    parser.add_argument("--seed", type=int, default=0, help="seed for --trace")
    parser.add_argument(
        "--save-record", type=Path, help="save a built-in trace as JSON"
    )
    parser.add_argument(
        "--frame",
        type=_frame_request,
        action="append",
        default=[],
        metavar="INDEX:PATH.png",
        help="save one numbered frame (0 is opening)",
    )
    args = parser.parse_args(argv)

    try:
        if args.input is not None:
            if args.save_record is not None:
                parser.error("--save-record requires --trace")
            record = load_record(args.input)
        else:
            trace = next(item for item in SCRIPTED_TRACES if item.name == args.trace)
            record = record_game(play_trace(trace, seed=args.seed))
        frame_paths = dict(args.frame)
        if len(frame_paths) != len(args.frame):
            raise ValueError("duplicate frame indices")
        if any(index > len(record.actions) for index in frame_paths):
            raise ValueError(f"frame index exceeds {len(record.actions)} actions")
        if args.save_record is not None:
            record.save(args.save_record)
        player = ReplayPlayer(record)
        renderer = None
        if frame_paths:
            from render.debug_renderer import DebugRenderer

            renderer = DebugRenderer()
        print(
            f"Verified replay | scenario {record.scenario.name} "
            f"v{record.scenario.version} | seed {record.seed} | "
            f"digest {record.digest}"
        )
        for index in range(len(record.actions) + 1):
            frame = player.frame() if index == 0 else player.step()
            if frame.action is not None:
                print(f"Action {index - 1}: {format_action(frame.action)}")
                for event in frame.events:
                    print("  " + format_event(event))
            print(format_snapshot(frame.snapshot))
            if index in frame_paths and renderer is not None:
                renderer.save_png(
                    frame.snapshot,
                    frame_paths[index],
                    last_action=frame.action,
                    events=frame.events,
                )
                print(f"  Frame {index}: {frame_paths[index]}")
    except (OSError, ValueError) as exc:
        print(f"Replay error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
