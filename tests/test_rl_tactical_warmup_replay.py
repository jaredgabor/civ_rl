"""Selected warm-up replay uses frozen checkpoint and validation receipts."""

import hashlib
import json

import pytest

from rl.tactical_scenarios import generate_tactical_suite
from rl.tactical_warmup_replay import _source


def test_replay_source_requires_matching_selected_report(tmp_path) -> None:
    suite = generate_tactical_suite(31)
    suite_path = tmp_path / "suite.json"
    suite.save(suite_path)
    checkpoint = tmp_path / "checkpoints" / "selected.zip"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"selected")
    identity = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "stage": "tactical-decision-warmup",
                "selected_checkpoint_sha256": identity,
                "suite_path": str(suite_path),
                "suite_digest": suite.digest,
            }
        )
    )
    validation = tmp_path / "validation"
    validation.mkdir()
    report = {
        "checkpoint_sha256": identity,
        "reports": {
            f"concentrate_defender:{script}": {
                "checkpoint_sha256": identity,
                "suite_digest": suite.digest,
            }
            for script in ("aggressive", "heal_until_full")
        },
    }
    path = validation / "update-0128.json"
    path.write_text(json.dumps(report))
    _, selected_report, selected_checkpoint, selected_suite = _source(tmp_path)
    assert selected_report == report
    assert selected_checkpoint == checkpoint
    assert selected_suite.digest == suite.digest
    report["reports"]["concentrate_defender:heal_until_full"]["suite_digest"] = "wrong"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="defender validation report differs"):
        _source(tmp_path)
