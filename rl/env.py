"""Gymnasium boundary for canonical, open-placement, and terrain siege."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from engine.game import Game
from engine.scenarios import InitialSiegeScenario, ScenarioSpec
from engine.types import Outcome
from rl.actions import ACTION_COUNT, action_mask, decode_action, normalize_action_id
from rl.config import AgentConfig, contract_versions, validate_seed
from rl.ea08_scenario_suite import EA08Scenario
from rl.environment_spec import (
    CORE_TERRAIN_PROFILES,
    EA08Suite,
    EnvironmentSpec,
    PlacementSuite,
    TerrainSuite,
)
from rl.observation import encode_observation, observation_size, validate_scenario
from rl.placements import Placement
from rl.rewards import transition_reward
from rl.terrain_layouts import PROFILES, TerrainLayout


class CivSiegeEnv(gym.Env[np.ndarray, int]):
    """One step is one action for any unit, or a global EndTurn."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(
        self,
        *,
        scenario: ScenarioSpec | None = None,
        environment: EnvironmentSpec = EnvironmentSpec(),
        suite: PlacementSuite | None = None,
        terrain_suite: TerrainSuite | None = None,
        ea08_suite: EA08Suite | None = None,
        config: AgentConfig = AgentConfig(),
        render_mode: str | None = None,
        allow_variable_scenario: bool = False,
    ) -> None:
        super().__init__()
        if scenario is not None and environment.mode != "canonical":
            raise ValueError("scenario and suite environment are ambiguous")
        scenario = InitialSiegeScenario() if scenario is None else scenario
        if not allow_variable_scenario:
            validate_scenario(scenario)
        terrain_mode = environment.mode.startswith("terrain_")
        open_mode = environment.mode in ("fixed", "train_pool")
        ea08_mode = environment.mode.startswith("ea08_")
        if environment.mode == "canonical":
            if suite is not None or terrain_suite is not None or ea08_suite is not None:
                raise ValueError("canonical mode cannot receive suite sources")
        elif open_mode:
            if suite is None or terrain_suite is not None or ea08_suite is not None:
                raise ValueError("placement mode requires exactly one placement suite")
            if suite.digest != environment.suite_digest:
                raise ValueError("suite digest differs from environment specification")
        elif terrain_mode:
            if suite is None or terrain_suite is None or ea08_suite is not None:
                raise ValueError("terrain mode requires both accepted suite sources")
            if (
                terrain_suite.digest != environment.suite_digest
                or terrain_suite.placement_digest != environment.placement_suite_digest
                or suite.digest != environment.placement_suite_digest
            ):
                raise ValueError("terrain suite digests differ from the specification")
        elif ea08_mode:
            if suite is not None or terrain_suite is not None or ea08_suite is None:
                raise ValueError("EA08 mode requires exactly one EA08 suite")
            if ea08_suite.digest != environment.suite_digest:
                raise ValueError("EA08 suite digest differs from the specification")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.config = config
        self.environment = environment
        self.suite = suite
        self.terrain_suite = terrain_suite
        self.ea08_suite = ea08_suite
        self.render_mode = render_mode
        self._scenario = scenario
        self.game = Game(scenario)
        self.action_space = spaces.Discrete(ACTION_COUNT)
        self.observation_space = spaces.Box(
            0.0,
            1.0,
            (observation_size(environment.observation_version),),
            np.float32,
        )
        self._ready = False
        self._renderer = None
        self._last_action = None
        self._last_events = ()
        self._layout: Placement | TerrainLayout | EA08Scenario | None = None
        self._source_rng: np.random.Generator | None = None
        self._layout_rng: np.random.Generator | None = None
        self._engine_rng: np.random.Generator | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            validate_seed(seed)
        if self.environment.mode in ("fixed", "terrain_fixed", "ea08_fixed"):
            identity_key = (
                "scenario_id" if self.environment.mode == "ea08_fixed" else "layout_id"
            )
            if type(options) is not dict or not {identity_key} <= set(options) <= {
                identity_key,
                "engine_seed",
            }:
                raise ValueError(f"fixed reset requires {identity_key}")
            source = (
                self.terrain_suite
                if self.environment.mode == "terrain_fixed"
                else self.ea08_suite
                if self.environment.mode == "ea08_fixed"
                else self.suite
            )
            layout = source.find(options[identity_key], self.environment.split)
            if "engine_seed" in options:
                validate_seed(options["engine_seed"])
        elif options:
            raise ValueError("this environment mode has no reset options")
        else:
            layout = None
        super().reset(seed=seed)
        if self.environment.mode == "canonical":
            engine_seed = (
                seed if seed is not None else int(self.np_random.integers(0, 2**32))
            )
        else:
            if seed is not None or self._layout_rng is None:
                root_seed = (
                    seed if seed is not None else int(self.np_random.integers(0, 2**32))
                )
                source_child, layout_child, engine_child = np.random.SeedSequence(
                    root_seed
                ).spawn(3)
                self._source_rng = np.random.default_rng(source_child)
                self._layout_rng = np.random.default_rng(layout_child)
                self._engine_rng = np.random.default_rng(engine_child)
            if self.environment.mode == "train_pool":
                if self._layout_rng.random() < self.environment.canonical_probability:
                    layout = None
                else:
                    pool = self.suite.for_split("train")
                    layout = pool[int(self._layout_rng.integers(len(pool)))]
            elif self.environment.mode in (
                "terrain_train_pool",
                "terrain_core_train_pool",
            ):
                draw = self._source_rng.random()
                if draw < self.environment.canonical_probability:
                    layout = None
                elif draw < (
                    self.environment.canonical_probability
                    + self.environment.placement_probability
                ):
                    pool = self.suite.for_split("train")
                    layout = pool[int(self._layout_rng.integers(len(pool)))]
                else:
                    profiles = (
                        CORE_TERRAIN_PROFILES
                        if self.environment.mode == "terrain_core_train_pool"
                        else PROFILES
                    )
                    profile = profiles[int(self._layout_rng.integers(len(profiles)))]
                    pool = self.terrain_suite.for_profile("train", profile)
                    layout = pool[int(self._layout_rng.integers(len(pool)))]
            elif self.environment.mode == "terrain_mountain_train_pool":
                pool = self.terrain_suite.for_profile("train", "mountains")
                layout = pool[int(self._layout_rng.integers(len(pool)))]
            elif self.environment.mode == "ea08_train_pool":
                if self._layout_rng.random() < self.environment.canonical_probability:
                    layout = None
                else:
                    pool = self.ea08_suite.for_split("train")
                    layout = pool[int(self._layout_rng.integers(len(pool)))]
            engine_seed = (
                options["engine_seed"]
                if self.environment.mode in ("fixed", "terrain_fixed", "ea08_fixed")
                and "engine_seed" in options
                else int(self._engine_rng.integers(0, 2**32))
            )
        self._layout = layout
        selected = self._scenario if layout is None else layout.scenario()
        self.game = Game(selected, seed=engine_seed)
        self._ready = True
        self._last_action, self._last_events = None, ()
        self._renderer = None
        return self._reset_observation(), self._info()

    def _reset_observation(self) -> np.ndarray:
        return encode_observation(
            self.game.snapshot(),
            0,
            version=self.environment.observation_version,
        )

    def _require_reset(self) -> None:
        if not self._ready:
            raise RuntimeError("reset the environment before using it")

    def _info(
        self,
        *,
        action_id=None,
        invalid_action=False,
        task_reward=0.0,
        shaping_reward=0.0,
        outcome_score=None,
        reward_compensation=None,
    ) -> dict:
        outcome = self.game.state.outcome
        snapshot = self.game.snapshot()
        terrain_layout = (
            self._layout if isinstance(self._layout, TerrainLayout) else None
        )
        placement_layout = self._layout if isinstance(self._layout, Placement) else None
        ea08_scenario = self._layout if isinstance(self._layout, EA08Scenario) else None
        family = (
            "canonical"
            if self._layout is None
            else "terrain-siege-v1"
            if terrain_layout is not None
            else "ea08-variable-plain-v1"
            if ea08_scenario is not None
            else "open-siege-placement-v1"
        )
        return {
            "engine_seed": self.game.seed,
            "environment_spec_version": self.environment.version,
            "layout_id": "canonical"
            if self._layout is None
            else ea08_scenario.scenario_id
            if ea08_scenario is not None
            else self._layout.layout_id,
            "scenario_family": family,
            "terrain_layout_id": None
            if terrain_layout is None
            else terrain_layout.layout_id,
            "base_placement_id": None
            if self._layout is None or ea08_scenario is not None
            else terrain_layout.base_layout_id
            if terrain_layout is not None
            else placement_layout.layout_id,
            "suite_digest": self.environment.suite_digest,
            "terrain_suite_digest": self.environment.suite_digest
            if self.environment.mode.startswith("terrain_")
            else None,
            "placement_suite_digest": self.environment.placement_suite_digest
            if self.environment.mode.startswith("terrain_")
            else None
            if self.environment.mode.startswith("ea08_")
            else self.environment.suite_digest,
            "split": "canonical" if self._layout is None else self._layout.split,
            "distance_stratum": None
            if self._layout is None or ea08_scenario is not None
            else self._layout.distance_stratum,
            "ea08_category": None if ea08_scenario is None else ea08_scenario.category,
            "board_width": self.game.scenario.width,
            "board_height": self.game.scenario.height,
            "roster_size": len(self.game.scenario.units),
            "terrain_profile": None
            if terrain_layout is None
            else terrain_layout.profile,
            "hill_count": 0 if terrain_layout is None else terrain_layout.hill_count,
            "mountain_count": 0
            if terrain_layout is None
            else terrain_layout.mountain_count,
            "river_edge_count": 0
            if terrain_layout is None
            else terrain_layout.river_edge_count,
            "scenario": self.game.scenario.name,
            "scenario_version": self.game.scenario.version,
            "contract_versions": contract_versions(
                observation_version=self.environment.observation_version
            ),
            "turn": self.game.state.turn,
            "action_count": len(self.game.actions),
            "action_id": action_id,
            "outcome": None if outcome is None else outcome.value,
            "is_success": outcome == Outcome.CITY_CAPTURED,
            "invalid_action": invalid_action,
            "task_reward": float(task_reward),
            "shaping_reward": float(shaping_reward),
            "outcome_score": outcome_score,
            "reward_compensation": reward_compensation,
            "events": () if invalid_action else self._last_events,
            "city_hp": snapshot.cities[0].hp,
            "city_active": snapshot.cities[0].active,
            "unit_hp": tuple(unit.hp for unit in snapshot.units),
            "alive_attackers": sum(unit.alive for unit in snapshot.units),
        }

    def action_masks(self) -> np.ndarray:
        self._require_reset()
        return action_mask(self.game)

    def step(self, action: int):
        self._require_reset()
        if self.game.state.outcome is not None:
            raise RuntimeError("episode has terminated; reset before another step")
        action_id = normalize_action_id(action)
        before = self.game.snapshot()
        if not self.action_masks()[action_id]:
            return (
                encode_observation(
                    before,
                    len(self.game.actions),
                    version=self.environment.observation_version,
                ),
                -1.0,
                False,
                False,
                self._info(action_id=action_id, invalid_action=True, task_reward=-1.0),
            )
        decoded = decode_action(action_id)
        events = self.game.apply(decoded)
        self._last_action, self._last_events = decoded, events
        after = self.game.snapshot()
        count = len(self.game.actions)
        reward = transition_reward(
            before,
            after,
            self.config,
            action_count=count,
            rules=self.game.scenario.rules,
        )
        return (
            encode_observation(
                after, count, version=self.environment.observation_version
            ),
            reward.total,
            after.outcome is not None,
            False,
            self._info(
                action_id=action_id,
                task_reward=reward.task,
                shaping_reward=reward.shaping,
                outcome_score=reward.outcome_score,
                reward_compensation=reward.compensation,
            ),
        )

    def render(self):
        self._require_reset()
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from render.debug_renderer import DebugRenderer

            self._renderer = DebugRenderer()
        return self._renderer.render_rgb_array(
            self.game.snapshot(),
            last_action=self._last_action,
            events=self._last_events,
        )

    def close(self) -> None:
        self._renderer = None
        self._ready = False
