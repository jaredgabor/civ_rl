"""Named deterministic action scripts; no policy or rendering dependency."""

from dataclasses import dataclass

from engine.actions import Action, EndTurn, MeleeAttack, Move, RangedAttack
from engine.game import Game
from engine.scenarios import (
    InitialSiegeScenario,
    ScenarioSpec,
    melee_only_defeat_scenario,
)
from engine.types import Owner, TargetKind


@dataclass(frozen=True, slots=True)
class ScriptedTrace:
    name: str
    scenario: ScenarioSpec
    actions: tuple[Action, ...]


INITIAL_VICTORY_TRACE = ScriptedTrace(
    name="initial-victory",
    scenario=InitialSiegeScenario(),
    actions=(
        Move(0, (3, 2)),
        MeleeAttack(0, TargetKind.CITY, 0),
        Move(1, (4, 3)),
        MeleeAttack(1, TargetKind.CITY, 0),
        Move(2, (2, 3)),
        RangedAttack(2, TargetKind.CITY, 0),
        EndTurn(Owner.ATTACKER),
        RangedAttack(2, TargetKind.CITY, 0),
        EndTurn(Owner.ATTACKER),
        MeleeAttack(0, TargetKind.CITY, 0),
        RangedAttack(2, TargetKind.CITY, 0),
        MeleeAttack(1, TargetKind.CITY, 0),
    ),
)

MELEE_ONLY_DEFEAT_TRACE = ScriptedTrace(
    name="melee-only-defeat",
    scenario=melee_only_defeat_scenario(),
    actions=(
        MeleeAttack(0, TargetKind.CITY, 0),
        EndTurn(Owner.ATTACKER),
        MeleeAttack(0, TargetKind.CITY, 0),
        EndTurn(Owner.ATTACKER),
        MeleeAttack(0, TargetKind.CITY, 0),
    ),
)

INITIAL_TIMEOUT_TRACE = ScriptedTrace(
    name="initial-timeout",
    scenario=InitialSiegeScenario(),
    actions=(EndTurn(Owner.ATTACKER),) * 20,
)

SCRIPTED_TRACES = (
    INITIAL_VICTORY_TRACE,
    MELEE_ONLY_DEFEAT_TRACE,
    INITIAL_TIMEOUT_TRACE,
)


def play_trace(trace: ScriptedTrace, seed: int = 0) -> Game:
    """Run a fully specified action trace through the public Game facade."""
    game = Game(trace.scenario, seed=seed)
    for action in trace.actions:
        game.apply(action)
    return game
