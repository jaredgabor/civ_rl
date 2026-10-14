"""Deterministic terrain-aware feasibility witness for Step 2 layouts."""

from engine.actions import EndTurn, MeleeAttack, MoveEvent, RangedAttack
from engine.combat import compute_damage, round_damage
from engine.game import Game
from engine.types import Outcome, Owner, TargetKind, Terrain
from rl.terrain_layouts import validate_family
from rl.terrain_pathing import route_attackers

MAX_SEARCH_EXPANSIONS = 200_000
MAX_WITNESS_ACTIONS = 140


class FeasibilityError(RuntimeError):
    """The bounded reference controller did not verify a terrain win."""


def witness_metrics(game: Game) -> dict[str, int]:
    hill_entries = 0
    river_crossings = 0
    for event in game.events:
        if not isinstance(event, MoveEvent):
            continue
        if game.state.map.terrain_at(event.destination) == Terrain.HILLS:
            hill_entries += 1
        if game.state.map.edge_has_river(event.source, event.destination):
            river_crossings += 1
    return {
        "hill_entries": hill_entries,
        "river_crossings": river_crossings,
    }


def verify_terrain_win(
    scenario,
    *,
    max_expansions: int = MAX_SEARCH_EXPANSIONS,
    max_actions: int = MAX_WITNESS_ACTIONS,
) -> Game:
    """Route through terrain, bombard safely, and verify melee capture."""
    validate_family(scenario)
    if type(max_expansions) is not int or max_expansions <= 0:
        raise ValueError("max_expansions must be a positive integer")
    if type(max_actions) is not int or not 1 <= max_actions <= MAX_WITNESS_ACTIONS:
        raise ValueError("max_actions must be 1..140")
    try:
        route = route_attackers(scenario, max_expansions=max_expansions)
    except RuntimeError as error:
        raise FeasibilityError(str(error)) from error
    game = Game(scenario, seed=0)
    for action in route:
        if len(game.actions) >= max_actions or game.state.outcome is not None:
            raise FeasibilityError("terrain route exceeded the turn/action limit")
        if action not in game.legal_actions():
            raise FeasibilityError(f"planned terrain action became illegal: {action}")
        game.apply(action)

    warrior_damage = round_damage(
        compute_damage(
            game.state.rules.unit(game.state.units.view(0).kind).melee_strength,
            game.state.rules.city_strength,
            rules=game.state.rules,
        )[0]
    )
    while game.state.outcome is None and len(game.actions) < max_actions:
        legal = game.legal_actions()
        city_hp = game.state.cities.view(0).hp
        finisher = next(
            (
                action
                for unit_id in (0, 1)
                if (action := MeleeAttack(unit_id, TargetKind.CITY, 0)) in legal
            ),
            None,
        )
        shot = RangedAttack(2, TargetKind.CITY, 0)
        if city_hp <= warrior_damage and finisher is not None:
            game.apply(finisher)
        elif shot in legal:
            game.apply(shot)
        else:
            end_turn = EndTurn(Owner.ATTACKER)
            if end_turn not in legal:
                raise FeasibilityError("controller has no legal combat continuation")
            game.apply(end_turn)
    if game.state.outcome != Outcome.CITY_CAPTURED:
        raise FeasibilityError(
            f"terrain controller ended with {game.state.outcome} "
            f"after {len(game.actions)} actions"
        )
    return game
