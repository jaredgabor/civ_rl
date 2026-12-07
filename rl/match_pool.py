"""Immutable checkpoint pool and episode-scoped frozen general-match opponents."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from engine.actions import Action
from engine.game import Game
from rl.candidates import DEFAULT_CANDIDATE_CAPACITY
from rl.match_observation import (
    build_match_decision,
    decision_observation,
    match_contract_versions,
    match_observation_space,
)
from rl.match_scripts import ScriptedMatchOpponent, ScriptStyle

POOL_VERSION = 1
MAX_RESIDENT_POLICIES = 8
BUCKET_WEIGHTS = {"latest": 0.5, "historical": 0.3, "script": 0.2}
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compatible(checkpoint: Path) -> MaskablePPO:
    model = MaskablePPO.load(checkpoint, device="cpu")
    if (
        model.policy.feature_schema != "match"
        or model.gamma != 1.0
        or model.observation_space != match_observation_space()
        or model.action_space.n != DEFAULT_CANDIDATE_CAPACITY
    ):
        raise ValueError(f"incompatible general-match checkpoint: {checkpoint}")
    model.policy.eval()
    model.policy.requires_grad_(False)
    return model


def create_pool(
    output: Path,
    *,
    latest: tuple[str, Path],
    historical: tuple[tuple[str, Path], ...] = (),
) -> dict:
    """Copy a small fixed opponent roster into one self-contained pool directory."""
    output = output.resolve()
    roster = ((latest[0], latest[1], "latest"),) + tuple(
        (name, path, "historical") for name, path in historical
    )
    names = [name for name, _, _ in roster]
    if (
        output.exists()
        or len(roster) > MAX_RESIDENT_POLICIES
        or len(names) != len(set(names))
        or any(not _SAFE_ID.fullmatch(name) for name in names)
    ):
        raise ValueError("pool destination, roster size, or policy IDs are invalid")
    sources = []
    for name, path, role in roster:
        source = path.resolve(strict=True)
        _compatible(source)
        sources.append((name, source, role, file_sha256(source)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="match-pool-", dir=output.parent) as tmp:
        staging = Path(tmp) / "pool"
        (staging / "checkpoints").mkdir(parents=True)
        policies = []
        for name, source, role, digest in sources:
            relative = Path("checkpoints") / f"{name}.zip"
            shutil.copy2(source, staging / relative)
            if file_sha256(staging / relative) != digest:
                raise ValueError("opponent snapshot changed during copy")
            policies.append(
                {
                    "id": name,
                    "role": role,
                    "file": relative.as_posix(),
                    "sha256": digest,
                    "source": str(source),
                }
            )
        manifest = {
            "version": POOL_VERSION,
            "contract_versions": match_contract_versions(),
            "bucket_weights": BUCKET_WEIGHTS,
            "max_resident_policies": MAX_RESIDENT_POLICIES,
            "policies": policies,
            "scripts": [style.value for style in ScriptStyle],
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        staging.rename(output)
    return manifest


class FrozenPolicyOpponent:
    """Inference-only policy; its RNG and model parameters stay outside PPO."""

    def __init__(
        self, model: MaskablePPO, seed: int, *, deterministic: bool = False
    ) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("opponent seed must be nonnegative")
        self.model = model
        self.seed = seed
        self.deterministic = deterministic
        self._rng = torch.Generator(device="cpu").manual_seed(seed)
        self._rng_state = self._rng.get_state()
        self.actions: list[Action] = []

    def choose_action(self, game: Game) -> Action:
        decision = build_match_decision(
            game,
            episode_identity=f"frozen:{self.seed}:{game.scenario.name}",
            perspective=game.state.active_owner,
        )
        observation = decision_observation(decision)
        mask = np.zeros(DEFAULT_CANDIDATE_CAPACITY, dtype=bool)
        mask[: decision.candidate_count] = True
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            torch.set_rng_state(self._rng_state)
            index, _ = self.model.predict(
                observation,
                deterministic=self.deterministic,
                action_masks=mask,
            )
            self._rng_state = torch.get_rng_state()
        action = decision.actions[int(index)]
        self.actions.append(action)
        return action


class OpponentPool:
    """A hash-checked, bounded CPU model cache with episode-level sampling."""

    def __init__(self, manifest_path: Path, *, max_resident: int = 8) -> None:
        if type(max_resident) is not int or not 1 <= max_resident <= 8:
            raise ValueError("resident policy cache size must be in [1, 8]")
        self.manifest_path = manifest_path.resolve(strict=True)
        self.manifest = json.loads(self.manifest_path.read_text())
        if (
            self.manifest.get("version") != POOL_VERSION
            or self.manifest.get("contract_versions") != match_contract_versions()
            or self.manifest.get("bucket_weights") != BUCKET_WEIGHTS
            or self.manifest.get("scripts") != [style.value for style in ScriptStyle]
        ):
            raise ValueError("opponent pool contract differs")
        entries = self.manifest.get("policies")
        if not isinstance(entries, list) or not 1 <= len(entries) <= 8:
            raise ValueError("opponent pool needs one to eight policies")
        names = [entry.get("id") for entry in entries]
        if len(names) != len(set(names)) or any(
            not isinstance(name, str) or not _SAFE_ID.fullmatch(name) for name in names
        ):
            raise ValueError("opponent pool policy IDs differ")
        if sum(entry.get("role") == "latest" for entry in entries) != 1 or any(
            entry.get("role") not in ("latest", "historical") for entry in entries
        ):
            raise ValueError("opponent pool needs exactly one latest policy")
        self.entries = {entry["id"]: entry for entry in entries}
        self.max_resident = max_resident
        self._cache: OrderedDict[str, MaskablePPO] = OrderedDict()
        for entry in entries:
            self._snapshot_path(entry)

    def _snapshot_path(self, entry: dict) -> Path:
        expected = f"checkpoints/{entry['id']}.zip"
        if entry.get("file") != expected:
            raise ValueError("opponent snapshot path differs")
        path = self.manifest_path.parent / expected
        if file_sha256(path) != entry.get("sha256"):
            raise ValueError("opponent snapshot hash differs")
        return path

    def model(self, name: str) -> MaskablePPO:
        if name not in self.entries:
            raise ValueError(f"unknown opponent policy: {name}")
        if name in self._cache:
            self._cache.move_to_end(name)
            return self._cache[name]
        path = self._snapshot_path(self.entries[name])
        model = _compatible(path)
        self._cache[name] = model
        if len(self._cache) > self.max_resident:
            self._cache.popitem(last=False)
        return model

    @property
    def resident_ids(self) -> tuple[str, ...]:
        return tuple(self._cache)

    def sample(self, rng: random.Random, seed: int):
        historical = [
            entry["id"]
            for entry in self.entries.values()
            if entry["role"] == "historical"
        ]
        latest = next(
            entry["id"] for entry in self.entries.values() if entry["role"] == "latest"
        )
        # With no history, its 30% share returns to the latest policy.
        buckets = (
            ("latest", "historical", "script") if historical else ("latest", "script")
        )
        weights = (0.5, 0.3, 0.2) if historical else (0.8, 0.2)
        bucket = rng.choices(buckets, weights=weights, k=1)[0]
        if bucket == "script":
            style = rng.choice(tuple(ScriptStyle))
            return f"script:{style.value}", ScriptedMatchOpponent(seed, style)
        name = latest if bucket == "latest" else rng.choice(historical)
        return name, FrozenPolicyOpponent(self.model(name), seed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latest", required=True, help="ID=checkpoint.zip")
    parser.add_argument(
        "--historical", action="append", default=[], help="ID=checkpoint.zip"
    )
    args = parser.parse_args()

    def entry(value: str) -> tuple[str, Path]:
        name, separator, path = value.partition("=")
        if not separator:
            parser.error("policy entries must be ID=checkpoint.zip")
        return name, Path(path)

    manifest = create_pool(
        args.output,
        latest=entry(args.latest),
        historical=tuple(map(entry, args.historical)),
    )
    print(
        json.dumps(
            {
                "manifest": str(args.output / "manifest.json"),
                "policies": manifest["policies"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
