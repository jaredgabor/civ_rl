"""Locked D07 validation/test banks and stratified attacker-policy evaluation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

import numpy as np

from engine.types import Outcome, Owner
from replay.codec import canonical_json
from rl.baselines import (
    ModelPolicy,
    cpu_threads,
    policy_uses_mps,
    preserve_random_state,
    seed_sampling,
)
from rl.config import EVALUATION_ACTION_LIMIT
from rl.defended_env import DefendedMixtureEnv
from rl.defended_suite import DefendedSuite
from rl.environment_spec import EA08Suite
from rl.model import ENTITY_ATTENTION_SCORER

BANK_VERSION = 1


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class D07EvaluationCase:
    family: str
    case_id: str
    split: str
    engine_seed: int
    sampling_seed: int
    deterministic: bool
    width: int
    height: int
    attacker_count: int
    defender_policy: str | None
    defender_kind: str | None


def build_bank(defended: DefendedSuite, ea08: EA08Suite, split: str) -> dict:
    if split not in ("validation", "test"):
        raise ValueError("D07 evaluation bank cannot use the training split")
    rows = []
    source = [
        (
            "defended",
            case.case_id,
            case.policy_seed,
            case.width,
            case.height,
            case.attacker_count,
            case.policy.value,
            case.defender_kind.name.lower(),
        )
        for case in defended.for_split(split)
    ]
    source.extend(
        (
            "ea08",
            case.scenario_id,
            0,
            case.width,
            case.height,
            len(case.units),
            None,
            None,
        )
        for case in ea08.for_split(split)
    )
    source.append(("canonical", "canonical", 0, 6, 6, 3, None, None))
    base = 7_070_000 if split == "validation" else 7_080_000
    for index, (
        family,
        case_id,
        fixed_seed,
        width,
        height,
        count,
        policy,
        kind,
    ) in enumerate(source):
        for sample in range(2):
            rows.append(
                asdict(
                    D07EvaluationCase(
                        family=family,
                        case_id=case_id,
                        split=split,
                        engine_seed=fixed_seed
                        if family == "defended"
                        else base + index,
                        sampling_seed=base + 10_000 + 2 * index + sample,
                        deterministic=sample == 0,
                        width=width,
                        height=height,
                        attacker_count=count,
                        defender_policy=policy,
                        defender_kind=kind,
                    )
                )
            )
    payload = {
        "version": BANK_VERSION,
        "split": split,
        "defended_suite_digest": defended.digest,
        "ea08_suite_digest": ea08.digest,
        "cases": rows,
    }
    payload["digest"] = _digest(payload)
    return payload


def validate_bank(
    payload: object, defended: DefendedSuite, ea08: EA08Suite
) -> tuple[D07EvaluationCase, ...]:
    if not isinstance(payload, dict) or payload.get("split") not in (
        "validation",
        "test",
    ):
        raise ValueError("invalid D07 evaluation bank")
    if payload != build_bank(defended, ea08, payload["split"]):
        raise ValueError("D07 bank differs from the frozen suite and seed protocol")
    return tuple(D07EvaluationCase(**row) for row in payload["cases"])


def write_banks(
    directory: str | Path, defended: DefendedSuite, ea08: EA08Suite
) -> None:
    directory = Path(directory)
    for split in ("validation", "test"):
        path = directory / f"{split}_bank.json"
        if path.exists():
            raise FileExistsError(path)
        path.write_text(
            json.dumps(build_bank(defended, ea08, split), indent=2, sort_keys=True)
            + "\n"
        )


def _summary(rows: list[dict]) -> dict:
    captures = [row for row in rows if row["outcome"] == Outcome.CITY_CAPTURED.value]
    return {
        "episodes": len(rows),
        "captures": len(captures),
        "capture_rate": len(captures) / len(rows) if rows else 0.0,
        "attacker_eliminations": sum(
            row["outcome"] == Outcome.ATTACKERS_DESTROYED.value for row in rows
        ),
        "turn_limits": sum(row["outcome"] == Outcome.TURN_LIMIT.value for row in rows),
        "garrison_stalemates": sum(
            row["outcome"] == Outcome.TURN_LIMIT.value and row["garrison_at_end"]
            for row in rows
        ),
        "mean_capture_turn": fmean(row["turn"] for row in captures)
        if captures
        else None,
        "mean_capture_actions": fmean(row["action_count"] for row in captures)
        if captures
        else None,
        "invalid_actions": sum(row["invalid_actions"] for row in rows),
    }


def stratify(rows: list[dict]) -> dict:
    def modes(selected: list[dict]) -> dict:
        return {
            "deterministic": _summary(
                [row for row in selected if row["deterministic"]]
            ),
            "stochastic": _summary(
                [row for row in selected if not row["deterministic"]]
            ),
        }

    result = {"overall": modes(rows)}
    for dimension in (
        "family",
        "shape",
        "attacker_count",
        "defender_policy",
        "defender_kind",
    ):
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            value = (
                f"{row['width']}x{row['height']}"
                if dimension == "shape"
                else row[dimension]
            )
            groups["none" if value is None else str(value)].append(row)
        result[dimension] = {key: modes(value) for key, value in sorted(groups.items())}
    return result


def evaluate_bank(
    policy: ModelPolicy,
    defended: DefendedSuite,
    ea08: EA08Suite,
    bank: dict,
    *,
    allow_test: bool = False,
) -> dict:
    """Run only a locked validation bank, unless final-test access is explicit."""
    if policy.model_family != ENTITY_ATTENTION_SCORER:
        raise ValueError("D07 evaluation requires the entity-attention model")
    cases = validate_bank(bank, defended, ea08)
    if bank["split"] == "test" and not allow_test:
        raise ValueError("D07 test bank requires explicit final-test authorization")
    env = DefendedMixtureEnv(defended, ea08, split=bank["split"], config=policy.config)
    rows = []
    try:
        with (
            preserve_random_state(include_mps=policy_uses_mps(policy)),
            cpu_threads(policy.config.torch_threads),
        ):
            for case in cases:
                seed_sampling(case.sampling_seed)
                rng = np.random.default_rng(case.sampling_seed)
                observation, info = env.reset(
                    seed=case.engine_seed,
                    options={"family": case.family, "case_id": case.case_id},
                )
                invalid = 0
                for step in range(EVALUATION_ACTION_LIMIT):
                    mask = env.action_masks()
                    selected = int(
                        policy.choose(
                            {name: value.copy() for name, value in observation.items()},
                            mask.copy(),
                            step=step,
                            deterministic=case.deterministic,
                            rng=rng,
                        )
                    )
                    if not 0 <= selected < len(mask) or not mask[selected]:
                        raise RuntimeError("D07 policy requested a masked action")
                    observation, _, terminated, truncated, info = env.step(selected)
                    invalid += int(info["invalid_action"])
                    if truncated or invalid:
                        raise RuntimeError("D07 evaluation produced an invalid step")
                    if terminated:
                        break
                else:
                    raise RuntimeError("D07 evaluation exceeded the action limit")
                rows.append(
                    {
                        **asdict(case),
                        "outcome": info["outcome"],
                        "turn": info["turn"],
                        "action_count": info["attacker_decision_count"],
                        "city_hp": info["city_hp"],
                        "alive_attackers": info["alive_attackers"],
                        "alive_defenders": info["alive_defenders"],
                        "garrison_at_end": (
                            (
                                garrison_id := env.game.state.unit_at(
                                    env.game.state.cities.view(0).position
                                )
                            )
                            is not None
                            and env.game.state.units.view(garrison_id).owner
                            == Owner.DEFENDER
                        ),
                        "invalid_actions": invalid,
                    }
                )
    finally:
        env.close()
    return {
        "version": BANK_VERSION,
        "split": bank["split"],
        "bank_digest": bank["digest"],
        "checkpoint_sha256": policy.checkpoint_identity or "in-memory",
        "summary": stratify(rows),
        "episodes": rows,
    }
