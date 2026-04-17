"""
experiment_tracker.py — Lightweight local experiment tracking.

Tracks runs in a structured directory:
  experiments/
    <experiment_name>/
      <run_id>/
        params.json
        metrics.jsonl      (append-only, one JSON per step)
        artifacts/         (saved files, plots, etc.)
        run_info.json

No external dependencies — pure stdlib + torch.
Compatible with the Trainer's `experiment` hook.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Run metadata
# ---------------------------------------------------------------------------

@dataclass
class RunInfo:
    run_id: str
    experiment_name: str
    status: str = "running"           # running | finished | failed
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    tags: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Experiment tracker
# ---------------------------------------------------------------------------

class ExperimentTracker:
    """
    Tracks hyperparameters, metrics, and artifacts for a single training run.

    Usage:
        exp = ExperimentTracker("my_experiment")
        exp.log_params({"lr": 0.001, "batch_size": 32})
        exp.log_metric("val_loss", 0.42, step=10)
        exp.log_artifact("confusion_matrix.png")
        exp.finish()
    """

    BASE_DIR = Path("experiments")

    def __init__(
        self,
        experiment_name: str,
        run_id: Optional[str] = None,
        tags: dict[str, str] = None,
    ):
        self.experiment_name = experiment_name
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.run_dir = self.BASE_DIR / experiment_name / self.run_id
        self.artifact_dir = self.run_dir / "artifacts"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(exist_ok=True)

        self.info = RunInfo(
            run_id=self.run_id,
            experiment_name=experiment_name,
            tags=tags or {}
        )
        self._params: dict[str, Any] = {}
        self._metrics_buffer: list[dict] = []

        self._save_run_info()
        print(f"[Tracker] Run {self.run_id} started → {self.run_dir}")

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters (immutable after logging in real MLflow — same rule here)."""
        self._params.update(params)
        with open(self.run_dir / "params.json", "w") as f:
            json.dump(self._params, f, indent=2, default=str)

    def log_metric(self, key: str, value: float, step: int = 0) -> None:
        """Append a scalar metric. Stored as JSONL for streaming reads."""
        record = {"key": key, "value": value, "step": step, "ts": time.time()}
        self._metrics_buffer.append(record)
        with open(self.run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")

    def log_metrics(self, metrics: dict[str, float], step: int = 0) -> None:
        for k, v in metrics.items():
            self.log_metric(k, v, step)

    def log_artifact(self, src_path: str, artifact_name: Optional[str] = None) -> None:
        """Copy a file into the run's artifact directory."""
        src = Path(src_path)
        dest = self.artifact_dir / (artifact_name or src.name)
        shutil.copy2(src, dest)
        print(f"  [Tracker] Artifact saved → {dest}")

    def set_tag(self, key: str, value: str) -> None:
        self.info.tags[key] = value
        self._save_run_info()

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------

    def finish(self, status: str = "finished") -> None:
        self.info.status = status
        self.info.end_time = time.time()
        self._save_run_info()
        duration = self.info.end_time - self.info.start_time
        print(f"[Tracker] Run {self.run_id} {status} in {duration:.1f}s → {self.run_dir}")

    def fail(self) -> None:
        self.finish(status="failed")

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def get_metrics(self, key: Optional[str] = None) -> list[dict]:
        """Load all logged metrics, optionally filtered by key."""
        path = self.run_dir / "metrics.jsonl"
        if not path.exists():
            return []
        records = [json.loads(line) for line in path.open()]
        if key:
            records = [r for r in records if r["key"] == key]
        return records

    def summary(self) -> dict:
        """Last value of each metric + params."""
        records = self.get_metrics()
        last_values = {}
        for r in records:
            last_values[r["key"]] = r["value"]
        return {
            "run_id": self.run_id,
            "experiment": self.experiment_name,
            "status": self.info.status,
            "params": self._params,
            "final_metrics": last_values,
            "tags": self.info.tags,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _save_run_info(self) -> None:
        with open(self.run_dir / "run_info.json", "w") as f:
            json.dump(asdict(self.info), f, indent=2)


# ---------------------------------------------------------------------------
# Experiment browser — load + compare runs
# ---------------------------------------------------------------------------

class ExperimentBrowser:
    """
    Load and compare all runs for an experiment.

    Usage:
        browser = ExperimentBrowser("my_experiment")
        df = browser.as_dataframe()
        browser.print_leaderboard()
    """

    def __init__(self, experiment_name: str, base_dir: str = "experiments"):
        self.exp_dir = Path(base_dir) / experiment_name
        if not self.exp_dir.exists():
            raise FileNotFoundError(f"No experiment found at {self.exp_dir}")

    def load_runs(self) -> list[dict]:
        runs = []
        for run_dir in sorted(self.exp_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            info_file = run_dir / "run_info.json"
            params_file = run_dir / "params.json"
            metrics_file = run_dir / "metrics.jsonl"

            if not info_file.exists():
                continue

            run = json.loads(info_file.read_text())
            if params_file.exists():
                run["params"] = json.loads(params_file.read_text())
            if metrics_file.exists():
                last = {}
                for line in metrics_file.open():
                    r = json.loads(line)
                    last[r["key"]] = r["value"]
                run["final_metrics"] = last

            runs.append(run)
        return runs

    def print_leaderboard(self, sort_by: str = "val_loss", ascending: bool = True) -> None:
        runs = self.load_runs()
        finished = [r for r in runs if r.get("status") == "finished"]

        def sort_key(r):
            return r.get("final_metrics", {}).get(sort_by, float("inf"))

        finished.sort(key=sort_key, reverse=not ascending)

        print(f"\n{'='*70}")
        print(f"  Experiment leaderboard — sorted by {sort_by}")
        print(f"{'='*70}")
        for i, r in enumerate(finished[:10]):
            metrics_str = " | ".join(
                f"{k}={v:.4f}" for k, v in r.get("final_metrics", {}).items()
                if isinstance(v, float)
            )
            print(f"  #{i+1} [{r['run_id']}] {metrics_str}")
            params = r.get("params", {})
            if params:
                params_str = " ".join(f"{k}={v}" for k, v in list(params.items())[:4])
                print(f"       params: {params_str}")

    def as_dataframe(self):
        """Returns a pandas DataFrame if available."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("Install pandas: pip install pandas")

        rows = []
        for run in self.load_runs():
            row = {
                "run_id": run["run_id"],
                "status": run.get("status"),
                **{f"param_{k}": v for k, v in run.get("params", {}).items()},
                **run.get("final_metrics", {}),
            }
            rows.append(row)
        return pd.DataFrame(rows)
