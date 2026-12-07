"""Inspect one D08 validation episode and render its replay frames.

Run ``python -m rl.defended_replay --help`` for the command-line interface.
Frame 0 is the opening; frame N is the state after engine action N-1. Defender
actions are engine actions and therefore have their own frame numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from debug.formatting import format_action, format_event, format_snapshot
from engine.actions import PhaseEvent
from engine.types import Owner
from replay.record import ReplayPlayer, record_game
from rl.baselines import ModelPolicy, cpu_threads, preserve_random_state, seed_sampling
from rl.config import EVALUATION_ACTION_LIMIT, AgentConfig
from rl.defended_env import DefendedMixtureEnv
from rl.defended_suite import DefendedSuite
from rl.environment_spec import EA08Suite
from rl.model import ENTITY_ATTENTION_SCORER


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frames(value: str) -> tuple[int, ...] | None:
    if value == "all":
        return None
    if value == "none":
        return ()
    try:
        frames = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "frames must be comma-separated integers"
        ) from exc
    if (
        not frames
        or any(frame < 0 for frame in frames)
        or len(set(frames)) != len(frames)
    ):
        raise argparse.ArgumentTypeError("frames must be distinct nonnegative integers")
    return frames


def _sources(run: Path, checkpoint_name: str) -> tuple[dict, dict, Path, dict]:
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest.get("stage") != "d08-warrior":
        raise ValueError("run is not a D08 warrior run")
    if checkpoint_name == "selected":
        selection = json.loads((run / "selection.json").read_text())
        report_path = Path(selection["report"])
        expected_sha = selection["checkpoint_sha256"]
    else:
        last = manifest["history"][-1]
        if last["step"] != manifest["end_timesteps"]:
            raise ValueError("latest checkpoint has no matching validation report")
        report_path = Path(last["report"])
        expected_sha = manifest["latest_checkpoint_sha256"]
    checkpoint = run / "checkpoints" / f"{checkpoint_name}.zip"
    actual_sha = _sha(checkpoint)
    report = json.loads(report_path.read_text())
    if actual_sha != expected_sha or report["checkpoint_sha256"] != actual_sha:
        raise ValueError("checkpoint and validation report identities differ")
    if report["split"] != "validation":
        raise ValueError("this utility only replays validation cases")
    return manifest, report, checkpoint, report_path


def replay_case(
    run: Path,
    case_id: str,
    *,
    mode: str = "deterministic",
    checkpoint_name: str = "selected",
    frames: tuple[int, ...] | None = None,
    output: Path | None = None,
) -> None:
    """Print a frozen validation trajectory and save requested PNG frames."""
    if mode not in ("deterministic", "stochastic"):
        raise ValueError("mode must be deterministic or stochastic")
    manifest, report, checkpoint, report_path = _sources(run, checkpoint_name)
    matching = [
        row
        for row in report["episodes"]
        if row["case_id"] == case_id
        and row["deterministic"] == (mode == "deterministic")
    ]
    if len(matching) != 1:
        raise ValueError("case ID and mode do not identify one validation episode")
    case = matching[0]
    defended = DefendedSuite.load(manifest["defended_suite_path"])
    ea08 = EA08Suite.load(manifest["ea08_suite_path"])
    if (
        defended.digest != manifest["defended_suite_digest"]
        or ea08.digest != manifest["ea08_suite_digest"]
    ):
        raise ValueError("suite identity differs from the run manifest")
    config = AgentConfig.from_dict(manifest["config"])
    model = MaskablePPO.load(checkpoint, device="cpu")
    policy = ModelPolicy(
        model,
        label=f"d08-{checkpoint_name}",
        config=config,
        model_family=ENTITY_ATTENTION_SCORER,
        checkpoint_identity=_sha(checkpoint),
    )
    env = DefendedMixtureEnv(defended, ea08, split="validation", config=config)
    try:
        if (
            model.observation_space != env.observation_space
            or model.action_space != env.action_space
        ):
            raise ValueError(
                "checkpoint observation/action spaces differ from the suite"
            )
        with preserve_random_state(), cpu_threads(config.torch_threads):
            seed_sampling(case["sampling_seed"])
            rng = np.random.default_rng(case["sampling_seed"])
            observation, info = env.reset(
                seed=case["engine_seed"],
                options={"family": case["family"], "case_id": case_id},
            )
            for step in range(EVALUATION_ACTION_LIMIT):
                mask = env.action_masks()
                selected = int(
                    policy.choose(
                        {name: value.copy() for name, value in observation.items()},
                        mask.copy(),
                        step=step,
                        deterministic=case["deterministic"],
                        rng=rng,
                    )
                )
                if not 0 <= selected < len(mask) or not mask[selected]:
                    raise RuntimeError("policy requested a masked action")
                observation, _, terminated, truncated, info = env.step(selected)
                if truncated or info["invalid_action"]:
                    raise RuntimeError("replayed episode produced an invalid step")
                if terminated:
                    break
            else:
                raise RuntimeError("replayed episode exceeded the action limit")
        city = env.game.state.cities.view(0)
        occupant = env.game.state.unit_at(city.position)
        garrison = (
            occupant is not None
            and env.game.state.units.view(occupant).owner == Owner.DEFENDER
        )
        actual = {
            "outcome": info["outcome"],
            "turn": info["turn"],
            "action_count": info["attacker_decision_count"],
            "city_hp": info["city_hp"],
            "alive_attackers": info["alive_attackers"],
            "alive_defenders": info["alive_defenders"],
            "garrison_at_end": garrison,
        }
        if any(case[name] != value for name, value in actual.items()):
            raise RuntimeError(
                f"replay differs from report: expected {case}, got {actual}"
            )
        record = record_game(env.game)
    finally:
        env.close()

    frame_numbers = (
        set(range(len(record.actions) + 1)) if frames is None else set(frames)
    )
    if any(frame > len(record.actions) for frame in frame_numbers):
        raise ValueError(f"frame index exceeds {len(record.actions)} engine actions")
    if frame_numbers and output is None:
        output = run / "replays" / case_id / f"{checkpoint_name}-{mode}"
    if output is not None and frame_numbers:
        output.mkdir(parents=True, exist_ok=True)
    print(f"Verified {case_id} | {mode} | {checkpoint_name} | {report_path}")
    print(
        f"Sampling seed {case['sampling_seed']} | {len(record.actions)} engine actions | replay {record.digest}"
    )
    player = ReplayPlayer(record)
    renderer = None
    if frame_numbers:
        from render.debug_renderer import DebugRenderer

        renderer = DebugRenderer()
    for index in range(len(record.actions) + 1):
        frame = player.frame() if index == 0 else player.step()
        if index == 0:
            print("Frame 0 (opening):")
            print(format_snapshot(frame.snapshot))
        else:
            print(f"Action {index - 1} -> frame {index}: {format_action(frame.action)}")
            for event in frame.events:
                if isinstance(event, PhaseEvent):
                    print(
                        f"  [{event.action_id}] {event.owner.name.lower()} phase began"
                    )
                else:
                    print(f"  {format_event(event)}")
        if index in frame_numbers and renderer is not None and output is not None:
            path = output / f"frame-{index:04d}.png"
            renderer.save_png(
                frame.snapshot, path, last_action=frame.action, events=frame.events
            )
            print(f"  Saved {path}")
    print("Final:")
    print(format_snapshot(record.final_snapshot))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="D08 seed run directory"
    )
    parser.add_argument("--case-id", required=True, help="validation case ID")
    parser.add_argument(
        "--mode", choices=("deterministic", "stochastic"), default="deterministic"
    )
    parser.add_argument(
        "--checkpoint", choices=("selected", "latest"), default="selected"
    )
    parser.add_argument(
        "--frames",
        type=_frames,
        default=None,
        help="all (default), none, or comma-separated frame numbers; 0 is opening",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="PNG directory (default: RUN/replays/CASE/CHECKPOINT-MODE)",
    )
    args = parser.parse_args(argv)
    try:
        replay_case(
            args.run,
            args.case_id,
            mode=args.mode,
            checkpoint_name=args.checkpoint,
            frames=args.frames,
            output=args.output,
        )
    except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
        parser.exit(2, f"Replay error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
