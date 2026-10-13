"""Compare saved validation outcomes across reward contracts without loading models."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rl.experiment import ExperimentBudget


def _average(values: list[int | float]) -> float | None:
    return None if not values else float(fmean(values))


def summarize_report(path: Path) -> dict:
    """Recompute gameplay metrics from episodes in either report schema."""
    data = json.loads(path.read_text())
    if data.get("evaluation_version") not in (1, 2):
        raise ValueError(f"unsupported evaluation version in {path}")
    episodes = data.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError(f"report has no episodes: {path}")
    summary = data.get("summary", {})
    if summary.get("episodes") != len(episodes):
        raise ValueError(f"episode count differs from summary: {path}")
    captures = [row for row in episodes if row["outcome"] == "city_captured"]
    timeouts = [row for row in episodes if row["outcome"] == "turn_limit"]
    if summary.get("captures") != len(captures):
        raise ValueError(f"capture count differs from summary: {path}")
    mean_actions = _average([row["action_count"] for row in episodes])
    if abs(mean_actions - summary["mean_actions"]) > 1e-8:
        raise ValueError(f"mean actions differ from summary: {path}")
    transient = (
        sum(row["reached_zero_hp_uncaptured"] for row in episodes)
        if all("reached_zero_hp_uncaptured" in row for row in episodes)
        else None
    )
    action_counts = (
        {
            kind: sum(row["action_counts"][kind] for row in episodes)
            for kind in ("move", "melee", "ranged", "end_turn")
        }
        if all("action_counts" in row for row in episodes)
        else None
    )
    return {
        "report": str(path.resolve()),
        "evaluation_version": data["evaluation_version"],
        "reward_version": data["contract_versions"]["reward"],
        "reward_preset": data.get("reward_parameters", {}).get("preset", "v1-original"),
        "mode": summary["mode"],
        "sampling_seeds": [row["sampling_seed"] for row in episodes],
        "engine_seeds": [row["engine_seed"] for row in episodes],
        "episodes": len(episodes),
        "captures": len(captures),
        "capture_rate": len(captures) / len(episodes),
        "mean_capture_turn": _average([row["turn"] for row in captures]),
        "median_capture_turn": None
        if not captures
        else float(median(row["turn"] for row in captures)),
        "mean_capture_actions": _average([row["action_count"] for row in captures]),
        "mean_actions": mean_actions,
        "mean_timeout_city_hp": _average([row["city_hp"] for row in timeouts]),
        "timeout_with_damage_fraction": None
        if not timeouts
        else sum(row["city_hp"] < 100 for row in timeouts) / len(timeouts),
        "reached_zero_hp_uncaptured_count": transient,
        "action_counts": action_counts,
        "outcomes": dict(Counter(row["outcome"] for row in episodes)),
    }


def load_run(arm: str, seed: int, directory: Path) -> list[dict]:
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["seed"] != seed or manifest["status"] != "complete":
        raise ValueError(f"run seed/status mismatch: {directory}")
    checkpoints = []
    for stochastic in sorted(
        (directory / "validation").glob("step-*/stochastic/report.json")
    ):
        step = int(stochastic.parents[1].name.removeprefix("step-"))
        deterministic = stochastic.parents[1] / "deterministic" / "report.json"
        if not deterministic.is_file():
            raise ValueError(f"missing deterministic report: {deterministic}")
        sampled = summarize_report(stochastic)
        greedy = summarize_report(deterministic)
        if sampled["mode"] != "stochastic" or greedy["mode"] != "deterministic":
            raise ValueError(f"incorrect evaluation modes at step {step}")
        checkpoints.append(
            {
                "arm": arm,
                "seed": seed,
                "step": step,
                "source_run": str(directory.resolve()),
                "stochastic": sampled,
                "deterministic": greedy,
            }
        )
    if not checkpoints:
        raise ValueError(f"run has no validation checkpoints: {directory}")
    return checkpoints


def compare_runs(runs: list[tuple[str, int, Path]]) -> dict:
    """Join same-step reports; identify checkpoints with no exact match."""
    by_key = {}
    for arm, seed, directory in runs:
        for checkpoint in load_run(arm, seed, directory):
            key = (arm, seed, checkpoint["step"])
            # Resumed segments can repeat their parent's final evaluation.
            if key in by_key:
                old = by_key[key]["stochastic"]
                new = checkpoint["stochastic"]
                if (
                    old["sampling_seeds"] != new["sampling_seeds"]
                    or old["captures"] != new["captures"]
                    or old["mean_actions"] != new["mean_actions"]
                ):
                    raise ValueError(f"inconsistent duplicate checkpoint: {key}")
            by_key[key] = checkpoint
    checkpoints = [by_key[key] for key in sorted(by_key)]
    banks = {tuple(item["stochastic"]["sampling_seeds"]) for item in checkpoints}
    if len(banks) != 1:
        raise ValueError("compared validation reports use different sampling banks")
    engine_banks = {tuple(item["stochastic"]["engine_seeds"]) for item in checkpoints}
    if len(engine_banks) != 1:
        raise ValueError("compared validation reports use different engine seeds")
    by_group = {}
    for item in checkpoints:
        by_group.setdefault((item["arm"], item["seed"]), []).append(item)
    common_steps = set.intersection(
        *(set(item["step"] for item in group) for group in by_group.values())
    )
    return {
        "comparison_version": 1,
        "validation_seeds": list(next(iter(banks))),
        "checkpoints": checkpoints,
        "common_steps": sorted(common_steps),
        "unmatched_steps": {
            f"{arm}:{seed}": sorted(set(item["step"] for item in group) - common_steps)
            for (arm, seed), group in sorted(by_group.items())
        },
    }


def save_comparison(data: dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "comparison.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    checkpoints = data["checkpoints"]
    latest = {}
    for item in checkpoints:
        key = (item["arm"], item["seed"])
        if key not in latest or item["step"] > latest[key]["step"]:
            latest[key] = item
    lines = [
        "# Reward experiment validation comparison",
        "",
        "All comparisons below use gameplay outcomes. Returns from different reward contracts are not directly comparable.",
        "",
        "| Arm | Seed | Latest actions | Stochastic captures | Deterministic capture | Mean capture turn | Mean successful actions | Mean timeout city HP | Mean episode actions |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def display(value):
        return (
            "unavailable"
            if value is None
            else f"{value:.2f}"
            if isinstance(value, float)
            else str(value)
        )

    for (arm, seed), item in sorted(latest.items()):
        sampled = item["stochastic"]
        greedy = item["deterministic"]
        lines.append(
            f"| {arm} | {seed} | {item['step']} | {sampled['captures']}/{sampled['episodes']} | "
            f"{greedy['captures']}/{greedy['episodes']} | {display(sampled['mean_capture_turn'])} | "
            f"{display(sampled['mean_capture_actions'])} | {display(sampled['mean_timeout_city_hp'])} | "
            f"{display(sampled['mean_actions'])} |"
        )
    lines.extend(
        [
            "",
            f"Exact shared checkpoint steps: {data['common_steps']}.",
            f"Unmatched steps: {data['unmatched_steps']}.",
            "Historical v1 training episodes did not log transient zero-HP counts per game; an unavailable value is not zero.",
            "",
            "Curves: ![Validation curves](curves.png)",
            "",
        ]
    )
    (directory / "comparison.md").write_text("\n".join(lines))
    metrics = (
        ("capture_rate", "Capture rate"),
        ("mean_capture_turn", "Capture turn among wins"),
        ("mean_timeout_city_hp", "City HP at timeout"),
        ("mean_actions", "Actions per episode"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    groups = {}
    for item in checkpoints:
        groups.setdefault((item["arm"], item["seed"]), []).append(item)
    for ax, (key, label) in zip(axes.flat, metrics):
        has_values = False
        for (arm, seed), group in sorted(groups.items()):
            ordered = sorted(group, key=lambda item: item["step"])
            has_values |= any(item["stochastic"][key] is not None for item in ordered)
            ax.plot(
                [item["step"] for item in ordered],
                [item["stochastic"][key] for item in ordered],
                marker=".",
                label=f"{arm} seed {seed}",
            )
        if not has_values:
            ax.text(
                0.5,
                0.5,
                "No observed captures"
                if key == "mean_capture_turn"
                else "No observations",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_yticks([])
        ax.set(xlabel="Training actions", ylabel=label)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(loc="best", fontsize="small")
    figure.tight_layout()
    figure.savefig(directory / "curves.png", dpi=130)
    plt.close(figure)
    return directory


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare saved Civ-RL validation reports"
    )
    parser.add_argument("--run", action="append", required=True, metavar="ARM:SEED:DIR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path)
    args = parser.parse_args(argv)
    try:
        runs = []
        for spec in args.run:
            arm, seed, path = spec.split(":", 2)
            if not arm or not seed.isdigit() or not path:
                raise ValueError("--run must be ARM:SEED:DIR")
            runs.append((arm, int(seed), Path(path)))
        budget = None
        if args.experiment_root is not None:
            budget = ExperimentBudget(args.experiment_root)
            budget._name(args.output)
            if budget.summary()["remaining_seconds"] <= 0:
                raise ValueError("the shared experiment wall-time cap is exhausted")
        started = perf_counter()
        data = compare_runs(runs)
        save_comparison(data, args.output)
        if budget is not None:
            budget.charge_evaluation(
                args.output, elapsed_seconds=perf_counter() - started
            )
        print(
            json.dumps(
                {
                    "common_steps": data["common_steps"],
                    "unmatched_steps": data["unmatched_steps"],
                },
                indent=2,
            )
        )
        return 0
    except (ValueError, OSError, KeyError) as error:
        print(f"Comparison error: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
