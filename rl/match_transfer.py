"""Versioned actor-only export of the selected tactical entity checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from engine.matches import MatchSpec, ObjectiveKind, TeamObjective
from engine.scenarios import UnitPlacement
from engine.types import Owner, UnitKind
from rl.entity_env import EntityCivSiegeEnv, entity_contract_versions
from rl.entity_policy import EntityAttentionActorCriticPolicy
from rl.match_env import MatchCivEnv
from rl.match_observation import (
    mapped_legacy_observation,
    match_contract_versions,
)

PARENT_DIGESTS = {
    0: "99fcab6147254c1fb8d1dacee2ee5ca9e9994409e4544711bb4deb0592884f3e",
    1: "491b29c463119ebb468eb9fa029615796f240ad85c44d72876d0d6a7402f5a6b",
}
SUITE_DIGEST = "788de668b982599e078cc7254851df18d9fa6359ae943eb34b9c87a9173bdb8a"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transfer_actor(source: MaskablePPO, target: MaskablePPO) -> tuple[str, ...]:
    """Copy the actor trunk and scorer, but never old critic/optimizer moments."""
    if (
        source.policy.feature_schema != "legacy"
        or target.policy.feature_schema != "match"
    ):
        raise ValueError("transfer requires legacy source and match target")
    original = source.policy.network.state_dict()
    converted = target.policy.network.state_dict()
    widened = {
        "unit_projection.weight",
        "city_projection.weight",
        "global_projection.weight",
    }
    copied = []
    with torch.no_grad():
        for name, old in original.items():
            if name.startswith("critic."):
                continue
            new = converted[name]
            if name in widened:
                if new.shape[:-1] != old.shape[:-1] or new.shape[-1] <= old.shape[-1]:
                    raise ValueError(f"unexpected expanded projection: {name}")
                new.zero_()
                new[..., : old.shape[-1]].copy_(old)
            elif new.shape == old.shape:
                new.copy_(old)
            else:
                raise ValueError(f"incompatible actor tensor: {name}")
            copied.append(name)
    target.policy.network.load_state_dict(converted)
    if target.policy.optimizer.state:
        raise ValueError("target optimizer was not freshly initialized")
    return tuple(copied)


def _probe_match() -> MatchSpec:
    return MatchSpec(
        name="transfer-probe",
        version=1,
        width=6,
        height=6,
        units=(
            UnitPlacement(Owner.ATTACKER, UnitKind.WARRIOR, (2, 1)),
            UnitPlacement(Owner.DEFENDER, UnitKind.WARRIOR, (2, 3)),
        ),
        cities=(),
        objectives=(
            TeamObjective(ObjectiveKind.ELIMINATE),
            TeamObjective(ObjectiveKind.ELIMINATE),
        ),
    )


def make_match_model(seed: int, env: MatchCivEnv | None = None) -> MaskablePPO:
    return MaskablePPO(
        EntityAttentionActorCriticPolicy,
        env or MatchCivEnv(_probe_match()),
        policy_kwargs={"candidate_capacity": 256, "feature_schema": "match"},
        n_steps=256,
        batch_size=64,
        n_epochs=5,
        learning_rate=3e-5,
        gamma=1.0,
        gae_lambda=0.95,
        clip_range=0.1,
        target_kl=0.02,
        ent_coef=0.01,
        max_grad_norm=0.5,
        seed=seed,
        device="cpu",
    )


def audit_legacy_logits(source: MaskablePPO, target: MaskablePPO) -> float:
    legacy = EntityCivSiegeEnv()
    observation, _ = legacy.reset(seed=7)
    mapped = mapped_legacy_observation(observation)
    source.policy.eval()
    target.policy.eval()
    with torch.no_grad():
        old_tensor, _ = source.policy.obs_to_tensor(observation)
        new_tensor, _ = target.policy.obs_to_tensor(mapped)
        old_logits, _ = source.policy.network(old_tensor)
        new_logits, _ = target.policy.network(new_tensor)
    max_error = float((old_logits - new_logits).abs().max())
    if not np.isfinite(max_error) or max_error > 1e-5:
        raise ValueError(f"legacy actor logits changed after transfer: {max_error}")
    legacy.close()
    return max_error


def export_seed(seed: int, root: Path, output: Path) -> dict:
    if seed not in PARENT_DIGESTS:
        raise ValueError("only the approved seed-0/seed-1 parents can be exported")
    parent = root / "outputs/rl/tactical-postkill-warmup" / f"seed{seed}"
    checkpoint = parent / "checkpoints/selected.zip"
    manifest = json.loads((parent / "manifest.json").read_text())
    digest = _sha256(checkpoint)
    if (
        digest != PARENT_DIGESTS[seed]
        or manifest["selected_checkpoint_sha256"] != digest
        or manifest["seed"] != seed
        or manifest["stage"] != "tactical-postkill-warmup"
        or manifest["suite_digest"] != SUITE_DIGEST
        or manifest["contract_versions"] != entity_contract_versions()
    ):
        raise ValueError("source checkpoint or provenance differs from approved parent")
    if output.exists():
        raise FileExistsError(output)
    source = MaskablePPO.load(checkpoint, device="cpu")
    target = make_match_model(seed)
    tensors = transfer_actor(source, target)
    error = audit_legacy_logits(source, target)
    output.mkdir(parents=True)
    saved = output / "initial.zip"
    target.save(saved)
    reloaded = MaskablePPO.load(saved, device="cpu")
    reload_error = audit_legacy_logits(source, reloaded)
    receipt = {
        "conversion_version": match_contract_versions()["conversion"],
        "seed": seed,
        "source_checkpoint": str(checkpoint.resolve()),
        "source_sha256": digest,
        "source_status": manifest["status"],
        "source_validation_score": manifest["selected_score"],
        "source_suite_digest": manifest["suite_digest"],
        "source_witness_digest": manifest["witness_digest"],
        "source_contract_versions": manifest["contract_versions"],
        "target_contract_versions": match_contract_versions(),
        "target_sha256": _sha256(saved),
        "feature_mapping": "legacy columns preserved; added unit/city/global columns zero; opponent objective ref absent",
        "copied_actor_tensors": tensors,
        "critic": "freshly initialized",
        "optimizer": "freshly initialized",
        "gamma": 1.0,
        "gae_lambda": 0.95,
        "max_legacy_logit_error": max(error, reload_error),
    }
    (output / "conversion.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1), required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_seed(args.seed, args.root, args.output), indent=2))


if __name__ == "__main__":
    main()
