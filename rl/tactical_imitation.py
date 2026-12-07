"""Actor-only behavioral cloning from verified tactical training witnesses."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from engine.actions import EndTurn, MeleeAttack
from engine.scripted_defender import DefenderPolicy
from engine.types import Outcome, TargetKind
from replay.codec import decode_action
from replay.record import record_game
from rl.tactical_scenarios import TacticalEnv, TacticalSuite
from rl.tactical_witnesses import load_witnesses

TACTIC_WEIGHTS = {
    "heal": 0.1,
    "finish": 0.1,
    "concentrate_city": 0.1,
    "concentrate_defender": 0.7,
}
DECISION_WEIGHTS = {
    "heal": 0.1,
    "finish": 0.1,
    "concentrate_city": 0.1,
    "opening": 0.28,
    "follow_up": 0.28,
    "completion": 0.14,
}
POST_KILL_WEIGHTS = {
    "heal": 0.1,
    "finish": 0.1,
    "concentrate_city": 0.1,
    "opening": 0.1,
    "follow_up": 0.1,
    "recover": 0.2,
    "ready_attack": 0.1,
    "city_attack": 0.15,
    "assault_pause": 0.05,
}


@dataclass(frozen=True)
class DecisionRow:
    case_id: str
    observation: dict
    actions: tuple[int, ...]


def _copy_observation(observation: dict) -> dict:
    return {key: value.copy() for key, value in observation.items()}


def _swapped_witness_wins(
    suite: TacticalSuite, case_id: str, actions: tuple, config
) -> bool:
    """Certify the other attacker order under both hidden defender scripts."""
    swapped = (actions[1], actions[0], *actions[2:])
    for policy in (DefenderPolicy.AGGRESSIVE, DefenderPolicy.HEAL_UNTIL_FULL):
        env = TacticalEnv(
            suite,
            split="train",
            allow_fixed_train_case=True,
            defender_policy_override=policy,
            config=config,
        )
        try:
            env.reset(options={"case_id": case_id})
            for index, action in enumerate(swapped):
                candidates = env.candidate_snapshot.actions
                if action not in candidates:
                    return False
                _, _, terminated, truncated, info = env.step(candidates.index(action))
                if (
                    truncated
                    or info["invalid_action"]
                    or (terminated and index != len(swapped) - 1)
                ):
                    return False
            if env.game.state.outcome != Outcome.CITY_CAPTURED:
                return False
        finally:
            env.close()
    return True


def decision_rows(
    suite: TacticalSuite, witnesses_path: str | Path, config
) -> dict[str, tuple[DecisionRow, ...]]:
    """Group verified witness states by tactical decision, not action frequency."""
    witnesses = load_witnesses(witnesses_path, suite)
    rows: dict[str, list[DecisionRow]] = defaultdict(list)
    env = TacticalEnv(suite, split="train", allow_fixed_train_case=True, config=config)
    try:
        for witness in witnesses:
            case_id = witness["case_id"]
            actions = tuple(decode_action(item) for item in witness["actions"])
            alternative = witness["tactic"] == "concentrate_defender" and (
                _swapped_witness_wins(suite, case_id, actions, config)
            )
            observation, _ = env.reset(options={"case_id": case_id})
            for step, action in enumerate(actions):
                candidates = env.candidate_snapshot.actions
                if action not in candidates:
                    raise ValueError(f"illegal witness action: {case_id}")
                category = witness["tactic"]
                labels = (candidates.index(action),)
                if category == "concentrate_defender":
                    category = (
                        ("opening", "follow_up")[step] if step < 2 else "completion"
                    )
                    if step == 0 and alternative:
                        labels = (labels[0], candidates.index(actions[1]))
                rows[category].append(
                    DecisionRow(case_id, _copy_observation(observation), labels)
                )
                observation, _, _, truncated, info = env.step(candidates.index(action))
                if truncated or info["invalid_action"]:
                    raise ValueError(f"invalid witness step: {case_id}")
            if (
                env.game.state.outcome != Outcome.CITY_CAPTURED
                or record_game(env.game).digest != witness["replay_digest"]
            ):
                raise ValueError(f"witness replay changed: {case_id}")
            if alternative:
                observation, _ = env.reset(options={"case_id": case_id})
                first = actions[1]
                candidates = env.candidate_snapshot.actions
                observation, _, _, truncated, info = env.step(candidates.index(first))
                if truncated or info["invalid_action"]:
                    raise ValueError(f"invalid alternative witness: {case_id}")
                candidates = env.candidate_snapshot.actions
                rows["follow_up"].append(
                    DecisionRow(
                        case_id,
                        _copy_observation(observation),
                        (candidates.index(actions[0]),),
                    )
                )
    finally:
        env.close()
    if set(rows) != set(DECISION_WEIGHTS):
        raise ValueError("decision demonstrations omit a category")
    return {name: tuple(rows[name]) for name in DECISION_WEIGHTS}


def post_kill_rows(
    suite: TacticalSuite, witnesses_path: str | Path, config
) -> dict[str, tuple[DecisionRow, ...]]:
    """Stratify verified continuation states by recovery and city-assault phase."""
    original = decision_rows(suite, witnesses_path, config)
    witnesses = load_witnesses(witnesses_path, suite)
    grouped = {name: list(original.get(name, ())) for name in POST_KILL_WEIGHTS}
    completion = iter(original["completion"])
    for witness in witnesses:
        if witness["tactic"] != "concentrate_defender":
            continue
        reached_city = False
        for encoded in witness["actions"][2:]:
            row = next(completion)
            if row.case_id != witness["case_id"]:
                raise ValueError("completion rows differ from witness order")
            action = decode_action(encoded)
            if isinstance(action, EndTurn):
                category = "assault_pause" if reached_city else "recover"
            elif (
                isinstance(action, MeleeAttack)
                and action.target_kind == TargetKind.CITY
            ):
                category = "city_attack" if reached_city else "ready_attack"
                reached_city = True
            else:
                raise ValueError("unexpected post-kill witness action")
            grouped[category].append(row)
    if next(completion, None) is not None or any(
        not values for values in grouped.values()
    ):
        raise ValueError("post-kill demonstrations omit or duplicate witness states")
    return {name: tuple(grouped[name]) for name in POST_KILL_WEIGHTS}


def decision_warmup(
    model: MaskablePPO,
    rows: dict[str, tuple[DecisionRow, ...]],
    *,
    updates: int,
    eval_every: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    max_grad_norm: float,
    on_evaluate: Callable[[int, float], bool],
    weights: dict[str, float] | None = None,
) -> list[dict]:
    """Balanced, masked multi-positive imitation with behavioral evaluation."""
    mixture = DECISION_WEIGHTS if weights is None else weights
    if (
        type(updates) is not int
        or updates < 1
        or type(eval_every) is not int
        or eval_every < 1
        or type(batch_size) is not int
        or batch_size < 1
        or not 0 < learning_rate <= 1
        or set(rows) != set(mixture)
        or not np.isclose(sum(mixture.values()), 1.0)
        or any(value <= 0 for value in mixture.values())
        or any(not examples for examples in rows.values())
    ):
        raise ValueError("invalid decision warm-up settings")
    names = tuple(mixture)
    probabilities = np.array([mixture[name] for name in names])
    rng = np.random.default_rng(seed)
    optimizer = model.policy.optimizer_class(
        model.policy.parameters(),
        lr=learning_rate,
        **model.policy.optimizer_kwargs,
    )
    history = []
    try:
        model.policy.train()
        for update in range(1, updates + 1):
            selected = [
                rows[names[int(index)]][int(rng.integers(len(rows[names[int(index)]])))]
                for index in rng.choice(len(names), size=batch_size, p=probabilities)
            ]
            observations = {
                key: torch.as_tensor(
                    np.stack([item.observation[key] for item in selected]),
                    device=model.device,
                )
                for key in selected[0].observation
            }
            distribution = model.policy.get_distribution(
                observations, action_masks=observations["candidate_mask"]
            )
            log_probabilities = []
            for label_index in range(max(len(item.actions) for item in selected)):
                indices = torch.as_tensor(
                    [
                        item.actions[min(label_index, len(item.actions) - 1)]
                        for item in selected
                    ],
                    dtype=torch.long,
                    device=model.device,
                )
                log_probability = distribution.log_prob(indices)
                present = torch.as_tensor(
                    [label_index < len(item.actions) for item in selected],
                    dtype=torch.bool,
                    device=model.device,
                )
                log_probabilities.append(
                    log_probability.masked_fill(~present, -torch.inf)
                )
            loss = -torch.logsumexp(torch.stack(log_probabilities), dim=0).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite decision imitation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), max_grad_norm)
            optimizer.step()
            if update % eval_every == 0 or update == updates:
                model.policy.eval()
                measured = float(loss.detach().cpu())
                stop = on_evaluate(update, measured)
                history.append({"update": update, "loss": measured})
                model.policy.train()
                if stop:
                    break
    finally:
        model.policy.eval()
    return history


def demonstration_rows(
    suite: TacticalSuite, witnesses_path: str | Path, config
) -> dict[str, tuple[tuple[dict, int], ...]]:
    """Replay every witness and collect legal raw observations/action indices."""
    witnesses = load_witnesses(witnesses_path, suite)
    rows: dict[str, list[tuple[dict, int]]] = defaultdict(list)
    env = TacticalEnv(suite, split="train", allow_fixed_train_case=True, config=config)
    try:
        for witness in witnesses:
            observation, _ = env.reset(options={"case_id": witness["case_id"]})
            for encoded in witness["actions"]:
                action = decode_action(encoded)
                candidates = env.candidate_snapshot.actions
                if action not in candidates:
                    raise ValueError(f"illegal witness action: {witness['case_id']}")
                index = candidates.index(action)
                rows[witness["tactic"]].append(
                    ({key: value.copy() for key, value in observation.items()}, index)
                )
                observation, _, _, truncated, info = env.step(index)
                if truncated or info["invalid_action"]:
                    raise ValueError(f"invalid witness step: {witness['case_id']}")
            if (
                env.game.state.outcome != Outcome.CITY_CAPTURED
                or record_game(env.game).digest != witness["replay_digest"]
            ):
                raise ValueError(f"witness replay changed: {witness['case_id']}")
    finally:
        env.close()
    if set(rows) != set(TACTIC_WEIGHTS):
        raise ValueError("demonstrations omit a retention tactic")
    return {name: tuple(rows[name]) for name in TACTIC_WEIGHTS}


def supervised_warmup(
    model: MaskablePPO,
    rows: dict[str, tuple[tuple[dict, int], ...]],
    *,
    updates: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    max_grad_norm: float,
) -> list[dict]:
    """Train masked actor log-likelihood; leave PPO optimizer fresh afterward."""
    if (
        type(updates) is not int
        or updates < 0
        or type(batch_size) is not int
        or batch_size < 1
        or not 0 < learning_rate <= 1
    ):
        raise ValueError("invalid supervised warm-up settings")
    names = tuple(TACTIC_WEIGHTS)
    weights = np.array([TACTIC_WEIGHTS[name] for name in names])
    rng = np.random.default_rng(seed)
    optimizer = model.policy.optimizer
    original_rates = [group["lr"] for group in optimizer.param_groups]
    history = []
    try:
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        model.policy.train()
        for update in range(updates):
            selected = []
            for tactic_index in rng.choice(len(names), size=batch_size, p=weights):
                examples = rows[names[int(tactic_index)]]
                selected.append(examples[int(rng.integers(len(examples)))])
            observations = {
                key: torch.as_tensor(
                    np.stack([item[0][key] for item in selected]),
                    device=model.device,
                )
                for key in selected[0][0]
            }
            actions = torch.as_tensor(
                [item[1] for item in selected], dtype=torch.long, device=model.device
            )
            mask = observations["candidate_mask"]
            _, log_probability, _ = model.policy.evaluate_actions(
                observations, actions, action_masks=mask
            )
            loss = -log_probability.mean()
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite supervised imitation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), max_grad_norm)
            optimizer.step()
            if update == 0 or (update + 1) % 32 == 0 or update + 1 == updates:
                history.append(
                    {"update": update + 1, "loss": float(loss.detach().cpu())}
                )
    finally:
        for group, rate in zip(optimizer.param_groups, original_rates, strict=True):
            group["lr"] = rate
        # PPO should not inherit Adam momentum from the supervised objective.
        if updates:
            optimizer.state.clear()
        model.policy.eval()
    return history
