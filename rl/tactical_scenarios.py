"""Small, replay-certified city-capture drills for entity-policy training."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from engine.actions import Action, EndTurn, MeleeAttack
from engine.game import Game
from engine.map import HexMap
from engine.scenarios import CityPlacement, ScenarioSpec, UnitPlacement
from engine.scripted_defender import DefenderPolicy
from engine.types import Outcome, Owner, TargetKind, UnitKind
from replay.codec import (
    canonical_json,
    decode_action,
    decode_scenario,
    encode_action,
    encode_scenario,
)
from replay.record import record_game
from rl.entity_env import EntityCivSiegeEnv

SUITE_VERSION = 2
EXPANDED_SUITE_VERSION = 3
BALANCED_SUITE_VERSION = 4
TACTICS = ("finish", "heal", "concentrate_city", "concentrate_defender")
TRAIN_PER_TACTIC = 6
ADDITIONAL_TRAIN_PER_TACTIC = 43
BALANCED_ADDITIONS = (("train", 11), ("validation", 19), ("test", 20))
_TRAIN_GEOMETRIES = (
    (7, 6, (2, 3)),
    (6, 7, (4, 2)),
    (8, 8, (4, 3)),
)
_DIAGNOSTIC_CENTER = (2, 2)


def _digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _scenario(
    case_id: str,
    tactic: str,
    width: int,
    height: int,
    center: tuple[int, int],
    rng: np.random.Generator,
) -> ScenarioSpec:
    row, col = center
    city = (row, col)
    neighbors = ((row - 1, col), (row, col - 1), (row + 1, col))
    if tactic == "finish":
        units = (
            UnitPlacement(
                Owner.ATTACKER,
                UnitKind.WARRIOR,
                neighbors[0],
                int(rng.integers(55, 101)),
            ),
        )
        city_hp = int(rng.integers(10, 26))
        limit = 3
    elif tactic == "heal":
        units = tuple(
            UnitPlacement(
                Owner.ATTACKER, UnitKind.WARRIOR, tile, int(rng.integers(28, 37))
            )
            for tile in neighbors[:2]
        )
        city_hp = 40
        limit = 5
    elif tactic == "concentrate_city":
        units = tuple(
            UnitPlacement(
                Owner.ATTACKER, UnitKind.WARRIOR, tile, int(rng.integers(50, 101))
            )
            for tile in neighbors
        ) + (
            UnitPlacement(
                Owner.DEFENDER,
                UnitKind.WARRIOR,
                (row - 2, col),
                int(rng.integers(60, 101)),
            ),
        )
        city_hp = 75
        limit = 1
    elif tactic == "concentrate_defender":
        units = (
            UnitPlacement(
                Owner.ATTACKER,
                UnitKind.WARRIOR,
                neighbors[0],
                int(rng.integers(40, 56)),
            ),
            UnitPlacement(
                Owner.ATTACKER,
                UnitKind.WARRIOR,
                neighbors[1],
                int(rng.integers(40, 56)),
            ),
            UnitPlacement(
                Owner.DEFENDER,
                UnitKind.WARRIOR,
                (row - 1, col - 1),
                int(rng.integers(50, 61)),
            ),
        )
        city_hp = 100
        limit = 20
    else:
        raise ValueError(f"unknown tactic: {tactic}")
    return ScenarioSpec(
        name=case_id,
        version=2,
        width=width,
        height=height,
        units=units,
        cities=(CityPlacement(Owner.DEFENDER, city, city_hp),),
        turn_limit=limit,
    )


def _witness(
    spec: ScenarioSpec, tactic: str, seed: int
) -> tuple[tuple[Action, ...], str]:
    game = Game(spec, seed=seed)

    def city(unit_id: int) -> MeleeAttack:
        return MeleeAttack(unit_id, TargetKind.CITY, 0)

    if tactic == "finish":
        actions = [city(0)]
    elif tactic == "heal":
        actions = [EndTurn(Owner.ATTACKER), city(0), city(1)]
    elif tactic == "concentrate_city":
        actions = [city(0), city(1), city(2)]
    else:
        actions = [
            MeleeAttack(0, TargetKind.UNIT, 2),
            MeleeAttack(1, TargetKind.UNIT, 2),
            EndTurn(Owner.ATTACKER),
        ]
        for action in actions:
            game.apply(action)
        while min(game.state.units.view(unit_id).hp for unit_id in (0, 1)) < 100:
            action = EndTurn(Owner.ATTACKER)
            game.apply(action)
            actions.append(action)
        actions.extend((city(0), city(1), EndTurn(Owner.ATTACKER)))
        actions.extend((city(0), city(1), EndTurn(Owner.ATTACKER)))
        actions.extend((EndTurn(Owner.ATTACKER), EndTurn(Owner.ATTACKER)))
        actions.extend((city(0), city(1)))
        for action in actions[len(game.actions) :]:
            game.apply(action)
        if game.state.outcome != Outcome.CITY_CAPTURED:
            raise ValueError("tactical witness did not capture the city")
        return tuple(actions), record_game(game).digest
    for action in actions:
        game.apply(action)
    if game.state.outcome != Outcome.CITY_CAPTURED:
        raise ValueError("tactical witness did not capture the city")
    return tuple(actions), record_game(game).digest


def _verify_randomized_geometry(case: TacticalCase) -> None:
    spec = case.spec
    if not (6 <= spec.width <= 10 and 6 <= spec.height <= 10):
        raise ValueError("randomized tactical case has invalid split or dimensions")
    if len(spec.cities) != 1:
        raise ValueError("randomized tactical case needs one city")
    city = spec.cities[0].position
    if not (0 < city[0] < spec.height - 1 and 0 < city[1] < spec.width - 1):
        raise ValueError("randomized tactical city must be interior")
    board = HexMap(spec.width, spec.height)
    attackers = [unit.position for unit in spec.units if unit.owner == Owner.ATTACKER]
    defenders = [unit.position for unit in spec.units if unit.owner == Owner.DEFENDER]
    if case.tactic == "finish":
        valid = (
            len(attackers) == 1
            and not defenders
            and board.are_neighbors(attackers[0], city)
        )
    elif case.tactic == "heal":
        valid = (
            len(attackers) == 2
            and not defenders
            and all(board.are_neighbors(tile, city) for tile in attackers)
        )
    elif case.tactic == "concentrate_city":
        valid = (
            len(attackers) == 3
            and len(defenders) == 1
            and all(board.are_neighbors(tile, city) for tile in attackers)
            and any(board.are_neighbors(defenders[0], tile) for tile in attackers)
        )
    else:
        valid = (
            len(attackers) == 2
            and len(defenders) == 1
            and board.are_neighbors(defenders[0], city)
            and all(
                board.are_neighbors(tile, city)
                and board.are_neighbors(tile, defenders[0])
                for tile in attackers
            )
        )
    if not valid:
        raise ValueError("randomized tactical positions violate tactic geometry")
    spec.build_state(seed=case.engine_seed)


@dataclass(frozen=True, slots=True)
class TacticalCase:
    case_id: str
    split: str
    tactic: str
    spec: ScenarioSpec
    engine_seed: int
    defender_policy: DefenderPolicy | None
    witness: tuple[Action, ...] | None
    witness_digest: str | None
    template_case_id: str | None = None

    def verify(self) -> None:
        if (
            self.split not in ("train", "validation", "test")
            or self.tactic not in TACTICS
        ):
            raise ValueError("invalid tactical case split or tactic")
        if self.spec.name != self.case_id:
            raise ValueError("tactical case name differs from scenario")
        if (self.defender_policy is None) != (self.tactic in ("finish", "heal")):
            raise ValueError("tactical defender policy differs from tactic")
        if self.witness is None:
            if self.witness_digest is not None or not self.template_case_id:
                raise ValueError("unwitnessed tactical case needs a source template")
            _verify_randomized_geometry(self)
            return
        if self.witness_digest is None or self.template_case_id is not None:
            raise ValueError("witnessed tactical case has inconsistent provenance")
        actions, digest = _witness(self.spec, self.tactic, self.engine_seed)
        if actions != self.witness or digest != self.witness_digest:
            raise ValueError("tactical capture witness differs from saved case")

    def to_dict(self) -> dict:
        data = {
            "case_id": self.case_id,
            "split": self.split,
            "tactic": self.tactic,
            "scenario": encode_scenario(self.spec),
            "engine_seed": self.engine_seed,
            "defender_policy": None
            if self.defender_policy is None
            else self.defender_policy.value,
        }
        if self.witness is not None:
            data["witness"] = [encode_action(action) for action in self.witness]
            data["witness_digest"] = self.witness_digest
        if self.template_case_id is not None:
            data["template_case_id"] = self.template_case_id
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "TacticalCase":
        required = {
            "case_id",
            "split",
            "tactic",
            "scenario",
            "engine_seed",
            "defender_policy",
        }
        witness_fields = {"witness", "witness_digest"}
        if set(data) not in (
            required | witness_fields,
            required | {"template_case_id"},
        ):
            raise ValueError("invalid tactical case fields")
        case = cls(
            case_id=data["case_id"],
            split=data["split"],
            tactic=data["tactic"],
            spec=decode_scenario(data["scenario"]),
            engine_seed=data["engine_seed"],
            defender_policy=None
            if data["defender_policy"] is None
            else DefenderPolicy(data["defender_policy"]),
            witness=(
                tuple(decode_action(action) for action in data["witness"])
                if witness_fields <= set(data)
                else None
            ),
            witness_digest=data.get("witness_digest"),
            template_case_id=data.get("template_case_id"),
        )
        case.verify()
        return case


@dataclass(frozen=True, slots=True)
class TacticalSuite:
    cases: tuple[TacticalCase, ...]
    generator_seed: int
    version: int = SUITE_VERSION
    source_suite_digest: str | None = None
    _digest_value: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.version not in (
            1,
            SUITE_VERSION,
            EXPANDED_SUITE_VERSION,
            BALANCED_SUITE_VERSION,
        ):
            raise ValueError("unsupported tactical suite version")
        if (self.version in (EXPANDED_SUITE_VERSION, BALANCED_SUITE_VERSION)) != (
            self.source_suite_digest is not None
        ):
            raise ValueError("expanded suite requires source suite digest")
        if self.version == BALANCED_SUITE_VERSION and any(
            sum(case.tactic == tactic and case.split == split for case in self.cases)
            != count
            for tactic in TACTICS
            for split, count in (("train", 60), ("validation", 20), ("test", 20))
        ):
            raise ValueError("balanced tactical suite needs 60/20/20 per tactic")
        object.__setattr__(self, "_digest_value", _digest(self._payload()))

    @property
    def digest(self) -> str:
        return self._digest_value

    def _payload(self) -> dict:
        payload = {
            "version": self.version,
            "generator_seed": self.generator_seed,
            "cases": [case.to_dict() for case in self.cases],
        }
        if self.source_suite_digest is not None:
            payload["source_suite_digest"] = self.source_suite_digest
        return payload

    def for_split(self, split: str) -> tuple[TacticalCase, ...]:
        return tuple(case for case in self.cases if case.split == split)

    def find(self, case_id: str, split: str) -> TacticalCase:
        matches = [case for case in self.for_split(split) if case.case_id == case_id]
        if len(matches) != 1:
            raise ValueError("unknown tactical case for split")
        return matches[0]

    def to_dict(self) -> dict:
        payload = self._payload()
        return {**payload, "digest": self.digest}

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        if destination.exists():
            raise FileExistsError(destination)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "TacticalSuite":
        data = json.loads(Path(path).read_text())
        base_fields = {"version", "generator_seed", "cases", "digest"}
        if data.get("version") in (EXPANDED_SUITE_VERSION, BALANCED_SUITE_VERSION):
            expected_fields = base_fields | {"source_suite_digest"}
        else:
            expected_fields = base_fields
        if set(data) != expected_fields or data["version"] not in (
            1,
            SUITE_VERSION,
            EXPANDED_SUITE_VERSION,
            BALANCED_SUITE_VERSION,
        ):
            raise ValueError("invalid tactical suite version or fields")
        payload = {key: value for key, value in data.items() if key != "digest"}
        if _digest(payload) != data["digest"]:
            raise ValueError("tactical suite digest differs")
        suite = cls(
            tuple(TacticalCase.from_dict(item) for item in data["cases"]),
            data["generator_seed"],
            data["version"],
            data.get("source_suite_digest"),
        )
        if len({case.case_id for case in suite.cases}) != len(suite.cases):
            raise ValueError("duplicate tactical case ID")
        return suite


def generate_tactical_suite(seed: int = 20261022) -> TacticalSuite:
    rng = np.random.default_rng(seed)
    cases: list[TacticalCase] = []
    for tactic in TACTICS:
        for split, count in (("train", TRAIN_PER_TACTIC), ("validation", 1)):
            for index in range(count):
                width, height, center = (
                    (7, 7, _DIAGNOSTIC_CENTER)
                    if split == "validation"
                    else _TRAIN_GEOMETRIES[int(rng.integers(len(_TRAIN_GEOMETRIES)))]
                )
                case_id = f"tactical-{split}-{tactic}-{index:03d}"
                spec = _scenario(case_id, tactic, width, height, center, rng)
                engine_seed = int(rng.integers(2**32))
                witness, digest = _witness(spec, tactic, engine_seed)
                case = TacticalCase(
                    case_id,
                    split,
                    tactic,
                    spec,
                    engine_seed,
                    DefenderPolicy.AGGRESSIVE
                    if tactic.startswith("concentrate")
                    else None,
                    witness,
                    digest,
                )
                case.verify()
                cases.append(case)
    return TacticalSuite(tuple(cases), seed)


def _randomized_spec(
    case_id: str,
    template: TacticalCase,
    width: int,
    height: int,
    city: tuple[int, int],
    direction: int,
    rng: np.random.Generator,
) -> ScenarioSpec | None:
    board = HexMap(width, height)
    neighbors = board.get_neighbors(*city)
    if len(neighbors) != 6:
        return None
    first = neighbors[direction]
    tactic = template.tactic
    if tactic == "finish":
        positions = (first,)
    elif tactic == "heal":
        second = neighbors[
            int(rng.choice([index for index in range(6) if index != direction]))
        ]
        positions = (first, second)
    elif tactic == "concentrate_city":
        others = rng.choice(
            [index for index in range(6) if index != direction], 2, replace=False
        )
        attackers = (first, *(neighbors[int(index)] for index in others))
        anchor = attackers[int(rng.integers(3))]
        available = [
            tile
            for tile in board.get_neighbors(*anchor)
            if tile != city and tile not in attackers
        ]
        if not available:
            return None
        positions = (*attackers, available[int(rng.integers(len(available)))])
    else:
        defender = first
        shared = [
            tile
            for tile in neighbors
            if tile != defender and board.are_neighbors(tile, defender)
        ]
        if len(shared) != 2:
            return None
        if int(rng.integers(2)):
            shared.reverse()
        positions = (*shared, defender)
    units = tuple(
        UnitPlacement(unit.owner, unit.kind, position, unit.hp)
        for unit, position in zip(template.spec.units, positions, strict=True)
    )
    original_city = template.spec.cities[0]
    return ScenarioSpec(
        name=case_id,
        version=template.spec.version,
        width=width,
        height=height,
        units=units,
        cities=(CityPlacement(original_city.owner, city, original_city.hp),),
        turn_limit=template.spec.turn_limit,
    )


def generate_expanded_tactical_suite(
    base: TacticalSuite, seed: int = 20261023
) -> TacticalSuite:
    """Retain D11 cases and add rotated training starts without new witnesses."""
    if base.version != SUITE_VERSION or any(
        len([case for case in base.for_split(split) if case.tactic == tactic]) != count
        for tactic in TACTICS
        for split, count in (("train", TRAIN_PER_TACTIC), ("validation", 1))
    ):
        raise ValueError("expanded suite requires the original D11 case structure")
    rng = np.random.default_rng(seed)
    cases = list(base.cases)
    identities = {
        (
            case.spec.width,
            case.spec.height,
            case.spec.cities[0].position,
            tuple((unit.position, unit.hp) for unit in case.spec.units),
        )
        for case in cases
    }
    for tactic in TACTICS:
        templates = [case for case in base.for_split("train") if case.tactic == tactic]
        dimensions = [
            (width, height) for height in range(6, 11) for width in range(6, 11)
        ]
        rng.shuffle(dimensions)
        directions = list(rng.permutation(6))
        for index in range(ADDITIONAL_TRAIN_PER_TACTIC):
            width, height = (
                dimensions[index]
                if index < len(dimensions)
                else dimensions[int(rng.integers(len(dimensions)))]
            )
            template = templates[index % len(templates)]
            case_id = f"tactical-train-{tactic}-{TRAIN_PER_TACTIC + index:03d}"
            for _ in range(100):
                city = (
                    int(rng.integers(1, height - 1)),
                    int(rng.integers(1, width - 1)),
                )
                spec = _randomized_spec(
                    case_id,
                    template,
                    width,
                    height,
                    city,
                    int(directions[index % 6]),
                    rng,
                )
                if spec is None:
                    continue
                identity = (
                    width,
                    height,
                    city,
                    tuple((unit.position, unit.hp) for unit in spec.units),
                )
                if identity not in identities:
                    break
            else:
                raise ValueError(f"could not place tactical case {case_id}")
            identities.add(identity)
            case = TacticalCase(
                case_id,
                "train",
                tactic,
                spec,
                int(rng.integers(2**32)),
                template.defender_policy,
                None,
                None,
                template.case_id,
            )
            case.verify()
            cases.append(case)
    return TacticalSuite(
        tuple(cases), seed, EXPANDED_SUITE_VERSION, source_suite_digest=base.digest
    )


def generate_balanced_tactical_suite(
    base: TacticalSuite, seed: int = 20261024
) -> TacticalSuite:
    """Retain the 200 v3 cases and add 200 cases across train/validation/test."""
    if base.version != EXPANDED_SUITE_VERSION or any(
        sum(case.tactic == tactic and case.split == split for case in base.cases)
        != count
        for tactic in TACTICS
        for split, count in (("train", 49), ("validation", 1))
    ):
        raise ValueError("balanced suite requires the 200-case expanded library")
    rng = np.random.default_rng(seed)
    cases = list(base.cases)
    identities = {
        (
            case.tactic,
            case.spec.width,
            case.spec.height,
            case.spec.cities[0].position,
            tuple(unit.position for unit in case.spec.units),
        )
        for case in cases
    }
    dimensions = [(width, height) for height in range(6, 11) for width in range(6, 11)]
    for tactic in TACTICS:
        templates = [
            case
            for case in base.for_split("train")
            if case.tactic == tactic and case.witness is not None
        ]
        if len(templates) != TRAIN_PER_TACTIC:
            raise ValueError("balanced suite needs the six witnessed HP templates")
        first_dimensions = dimensions.copy()
        second_dimensions = dimensions.copy()
        rng.shuffle(first_dimensions)
        rng.shuffle(second_dimensions)
        shuffled_dimensions = first_dimensions + second_dimensions
        dimension_index = 0
        template_index = 0
        for split, count in BALANCED_ADDITIONS:
            first_index = sum(
                case.tactic == tactic and case.split == split for case in base.cases
            )
            directions = [int(value) for value in rng.permutation(6)]
            for offset in range(count):
                width, height = shuffled_dimensions[dimension_index]
                dimension_index += 1
                template = templates[template_index % len(templates)]
                template_index += 1
                case_id = f"tactical-{split}-{tactic}-{first_index + offset:03d}"
                for _ in range(200):
                    city = (
                        int(rng.integers(1, height - 1)),
                        int(rng.integers(1, width - 1)),
                    )
                    spec = _randomized_spec(
                        case_id,
                        template,
                        width,
                        height,
                        city,
                        directions[offset % 6],
                        rng,
                    )
                    if spec is None:
                        continue
                    identity = (
                        tactic,
                        width,
                        height,
                        city,
                        tuple(unit.position for unit in spec.units),
                    )
                    if identity not in identities:
                        break
                else:
                    raise ValueError(f"could not place tactical case {case_id}")
                identities.add(identity)
                case = TacticalCase(
                    case_id,
                    split,
                    tactic,
                    spec,
                    int(rng.integers(2**32)),
                    template.defender_policy,
                    None,
                    None,
                    template.case_id,
                )
                case.verify()
                cases.append(case)
    return TacticalSuite(
        tuple(cases), seed, BALANCED_SUITE_VERSION, source_suite_digest=base.digest
    )


class TacticalEnv(EntityCivSiegeEnv):
    """Entity-policy-compatible tactical resets; validation IDs are explicit."""

    def __init__(
        self,
        suite: TacticalSuite,
        *,
        split: str = "train",
        tactic: str | None = None,
        tactic_weights: dict[str, float] | None = None,
        healing_defender_probability: float | None = None,
        defender_policy_override: DefenderPolicy | None = None,
        allow_fixed_train_case: bool = False,
        **kwargs,
    ) -> None:
        if split not in ("train", "validation", "test") or not suite.for_split(split):
            raise ValueError("unknown or empty tactical split")
        if tactic is not None and tactic not in TACTICS:
            raise ValueError("unknown tactical tactic")
        if healing_defender_probability is not None and (
            split != "train"
            or type(healing_defender_probability) not in (int, float)
            or not 0 <= healing_defender_probability <= 1
            or defender_policy_override is not None
        ):
            raise ValueError(
                "healing defender mix requires training and probability [0, 1]"
            )
        if defender_policy_override is not None and (
            (split == "train" and not allow_fixed_train_case)
            or defender_policy_override
            not in (
                DefenderPolicy.AGGRESSIVE,
                DefenderPolicy.HEAL_UNTIL_FULL,
            )
        ):
            raise ValueError(
                "defender override requires evaluation and a supported policy"
            )
        if type(allow_fixed_train_case) is not bool:
            raise ValueError("allow_fixed_train_case must be a boolean")
        if tactic_weights is not None:
            if split != "train" or tactic is not None:
                raise ValueError(
                    "weighted tactical sampling requires unfiltered training"
                )
            if (
                not tactic_weights
                or any(name not in TACTICS for name in tactic_weights)
                or any(
                    not np.isfinite(weight) or weight <= 0
                    for weight in tactic_weights.values()
                )
                or not np.isclose(sum(tactic_weights.values()), 1.0)
            ):
                raise ValueError("tactical weights must be positive and sum to one")
        pool = tuple(
            case
            for case in suite.for_split(split)
            if tactic is None or case.tactic == tactic
        )
        if not pool:
            raise ValueError("tactical split has no cases for the selected tactic")
        self.tactical_suite = suite
        self.split = split
        self.tactic = tactic
        self.pool = pool
        self.tactic_weights = (
            dict(tactic_weights) if tactic_weights is not None else None
        )
        self.healing_defender_probability = healing_defender_probability
        self.defender_policy_override = defender_policy_override
        self.allow_fixed_train_case = allow_fixed_train_case
        self.weighted_pools = (
            {
                name: tuple(case for case in pool if case.tactic == name)
                for name in tactic_weights
            }
            if tactic_weights is not None
            else None
        )
        if self.weighted_pools is not None and any(
            not cases for cases in self.weighted_pools.values()
        ):
            raise ValueError("weighted tactical sampling needs every requested tactic")
        self._tactical_rng: np.random.Generator | None = None
        self._tactical_case: TacticalCase | None = None
        super().__init__(scenario=pool[0].spec, **kwargs)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None or self._tactical_rng is None:
            self._tactical_rng = np.random.default_rng(seed)
        if self.split in ("validation", "test") or (
            self.split == "train"
            and self.allow_fixed_train_case
            and options is not None
        ):
            if type(options) is not dict or set(options) != {"case_id"}:
                raise ValueError("tactical evaluation requires a case ID")
            case = self.tactical_suite.find(options["case_id"], self.split)
            if case not in self.pool:
                raise ValueError("tactical case has a different tactic")
        else:
            if options is not None:
                raise ValueError("tactical training cannot select a fixed case")
            pool = self.pool
            if self.weighted_pools is not None:
                names = tuple(self.weighted_pools)
                weights = tuple(self.tactic_weights[name] for name in names)
                name = names[int(self._tactical_rng.choice(len(names), p=weights))]
                pool = self.weighted_pools[name]
            case = pool[int(self._tactical_rng.integers(len(pool)))]
        self._tactical_case = case
        self._scenario = case.spec
        self._defender_policy = case.defender_policy
        if case.tactic == "concentrate_defender":
            if self.defender_policy_override is not None:
                self._defender_policy = self.defender_policy_override
            elif self.healing_defender_probability is not None:
                self._defender_policy = (
                    DefenderPolicy.HEAL_UNTIL_FULL
                    if self._tactical_rng.random() < self.healing_defender_probability
                    else DefenderPolicy.AGGRESSIVE
                )
        return super().reset(seed=case.engine_seed)

    def _episode_identity(self) -> str:
        case = self._tactical_case
        return f"tactical-{self._episode_serial}:{case.case_id if case else 'unset'}:engine-seed-{self.game.seed}"

    def _info(self, **kwargs) -> dict:
        info = super()._info(**kwargs)
        if self._tactical_case is not None:
            info.update(
                tactical_case_id=self._tactical_case.case_id,
                tactical_tactic=self._tactical_case.tactic,
                tactical_split=self.split,
                tactical_suite_digest=self.tactical_suite.digest,
            )
        return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--base-suite", type=Path, help="expand a v2 or v3 suite")
    args = parser.parse_args(argv)
    if args.base_suite is None:
        suite = generate_tactical_suite(args.seed)
    else:
        base = TacticalSuite.load(args.base_suite)
        suite = (
            generate_expanded_tactical_suite(base, args.seed)
            if base.version == SUITE_VERSION
            else generate_balanced_tactical_suite(base, args.seed)
        )
    suite.save(args.output)
    print(
        f"Saved {len(suite.cases)} tactical cases to {args.output} | digest {suite.digest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
