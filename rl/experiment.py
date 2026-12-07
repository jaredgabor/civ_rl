"""Conservative shared transition and wall-time accounting for an RL experiment."""

import fcntl
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

DEFAULT_MAX_ACTIONS = 3_000_000
DEFAULT_MAX_SECONDS = 7_200.0


class ExperimentBudget:
    def __init__(
        self,
        root: str | Path,
        *,
        max_actions: int = DEFAULT_MAX_ACTIONS,
        max_seconds: float = DEFAULT_MAX_SECONDS,
    ) -> None:
        if type(max_actions) is not int or max_actions <= 0:
            raise ValueError("experiment action limit must be positive")
        if (
            type(max_seconds) not in (int, float)
            or not math.isfinite(max_seconds)
            or max_seconds <= 0
        ):
            raise ValueError("experiment time limit must be finite and positive")
        self.root = Path(root).resolve()
        self.max_actions = max_actions
        self.max_seconds = float(max_seconds)
        self.path = self.root / "experiment.json"

    @contextmanager
    def _locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / ".budget.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _load(self) -> dict:
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if (
                data.get("version") != 1
                or data.get("max_actions") != self.max_actions
                or data.get("max_seconds") != self.max_seconds
                or not isinstance(data.get("runs"), list)
            ):
                raise ValueError("existing experiment budget has incompatible limits")
            return data
        return {
            "version": 1,
            "max_actions": self.max_actions,
            "max_seconds": self.max_seconds,
            "runs": [],
        }

    def _save(self, data: dict) -> None:
        temporary = self.root / ".experiment.json.tmp"
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        os.replace(temporary, self.path)

    def _name(self, directory: str | Path) -> str:
        path = Path(directory).resolve()
        if path == self.root or not path.is_relative_to(self.root):
            raise ValueError("run output must be inside the experiment directory")
        return str(path.relative_to(self.root))

    def initialize(self) -> dict:
        """Materialize an empty compatible ledger before any run is claimed."""
        with self._locked():
            data = self._load()
            if not self.path.exists():
                self._save(data)
        return self.summary()

    def claim(
        self,
        directory: str | Path,
        *,
        seed: int,
        stage: str,
        requested_actions: int,
        rollout_size: int,
    ) -> float:
        """Reserve a rounded rollout budget and return remaining wall seconds."""
        name = self._name(directory)
        if type(requested_actions) is not int or requested_actions <= 0:
            raise ValueError("requested actions must be positive")
        if type(rollout_size) is not int or rollout_size <= 0:
            raise ValueError("rollout size must be positive")
        if not stage or not isinstance(stage, str):
            raise ValueError("experiment stage must be a nonempty name")
        reserved = math.ceil(requested_actions / rollout_size) * rollout_size
        with self._locked():
            data = self._load()
            if any(item["status"] == "running" for item in data["runs"]):
                raise RuntimeError(
                    "an experiment run is still active or needs reconciliation"
                )
            if any(item["directory"] == name for item in data["runs"]):
                raise FileExistsError(f"experiment already contains run {name}")
            spent = sum(item["actual_actions"] for item in data["runs"])
            seconds = sum(item["elapsed_seconds"] for item in data["runs"])
            if reserved > self.max_actions - spent:
                raise ValueError(
                    "requested run exceeds the shared experiment action cap"
                )
            remaining_seconds = self.max_seconds - seconds
            if remaining_seconds <= 0:
                raise ValueError("the shared experiment wall-time cap is exhausted")
            data["runs"].append(
                {
                    "directory": name,
                    "seed": seed,
                    "stage": stage,
                    "status": "running",
                    "requested_actions": requested_actions,
                    "reserved_actions": reserved,
                    "actual_actions": 0,
                    "elapsed_seconds": 0.0,
                }
            )
            self._save(data)
        return remaining_seconds

    def finish(
        self,
        directory: str | Path,
        *,
        actual_actions: int,
        elapsed_seconds: float,
        status: str,
    ) -> None:
        name = self._name(directory)
        if status not in ("complete", "failed"):
            raise ValueError("run status must be complete or failed")
        if type(actual_actions) is not int or actual_actions < 0:
            raise ValueError("actual actions must be nonnegative")
        if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError("elapsed seconds must be finite and nonnegative")
        with self._locked():
            data = self._load()
            matches = [
                item
                for item in data["runs"]
                if item["directory"] == name and item["status"] == "running"
            ]
            if len(matches) != 1:
                raise RuntimeError("no active budget reservation for this run")
            item = matches[0]
            if actual_actions > item["reserved_actions"]:
                raise ValueError("run exceeded its reserved action budget")
            item["status"] = status
            item["actual_actions"] = actual_actions
            item["elapsed_seconds"] = elapsed_seconds
            self._save(data)

    def charge_evaluation(
        self, directory: str | Path, *, elapsed_seconds: float
    ) -> None:
        """Add one completed standalone evaluation without altering old runs."""
        name = self._name(directory)
        if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError(
                "evaluation elapsed_seconds must be finite and nonnegative"
            )
        with self._locked():
            data = self._load()
            if any(item["status"] == "running" for item in data["runs"]):
                raise RuntimeError("an experiment run is still active")
            if any(item["directory"] == name for item in data["runs"]):
                raise FileExistsError(f"experiment already contains run {name}")
            remaining = self.max_seconds - sum(
                item["elapsed_seconds"] for item in data["runs"]
            )
            if remaining <= 0:
                raise ValueError("the shared experiment wall-time cap is exhausted")
            data["runs"].append(
                {
                    "directory": name,
                    "seed": None,
                    "stage": "evaluation",
                    "status": "complete",
                    "requested_actions": 0,
                    "reserved_actions": 0,
                    "actual_actions": 0,
                    "elapsed_seconds": elapsed_seconds,
                }
            )
            self._save(data)

    def revise_limits(
        self, *, max_actions: int, max_seconds: float, reason: str
    ) -> dict:
        """Expand an idle ledger's approved limits without erasing its charges."""
        if type(max_actions) is not int or max_actions <= 0:
            raise ValueError("experiment action limit must be positive")
        if (
            type(max_seconds) not in (int, float)
            or not math.isfinite(max_seconds)
            or max_seconds <= 0
        ):
            raise ValueError("experiment time limit must be finite and positive")
        if type(reason) is not str or not reason.strip():
            raise ValueError("budget revision requires a nonempty reason")
        with self._locked():
            data = self._load()
            if any(item["status"] == "running" for item in data["runs"]):
                raise RuntimeError("cannot revise limits while a run is active")
            if max_actions < data["max_actions"] or max_seconds < data["max_seconds"]:
                raise ValueError("budget revisions cannot reduce approved limits")
            if (max_actions, float(max_seconds)) == (
                data["max_actions"],
                data["max_seconds"],
            ):
                raise ValueError("budget revision must change at least one limit")
            revisions = data.setdefault("limit_revisions", [])
            revisions.append(
                {
                    "from": {
                        "max_actions": data["max_actions"],
                        "max_seconds": data["max_seconds"],
                    },
                    "to": {
                        "max_actions": max_actions,
                        "max_seconds": float(max_seconds),
                    },
                    "reason": reason.strip(),
                }
            )
            data["max_actions"] = max_actions
            data["max_seconds"] = float(max_seconds)
            self._save(data)
        self.max_actions = max_actions
        self.max_seconds = float(max_seconds)
        return self.summary()

    def summary(self) -> dict:
        with self._locked():
            data = self._load()
        used_actions = sum(item["actual_actions"] for item in data["runs"])
        used_seconds = sum(item["elapsed_seconds"] for item in data["runs"])
        return {
            **data,
            "used_actions": used_actions,
            "remaining_actions": self.max_actions - used_actions,
            "used_seconds": used_seconds,
            "remaining_seconds": self.max_seconds - used_seconds,
        }
