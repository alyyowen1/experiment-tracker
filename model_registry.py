"""
model_registry.py — Local model registry for versioning trained models.

Organizes models by name + version with provenance metadata (run_id, metrics, params).
Supports promotion stages: Staging → Production.

Structure:
  registry/
    <model_name>/
      versions.json
      v1/
        model.pt
        metadata.json
      v2/
        ...

Usage:
    registry = ModelRegistry()
    version = registry.register(
        model_name="sentiment_classifier",
        model=trained_model,
        run_id="abc123",
        metrics={"val_accuracy": 0.91},
        params={"hidden_dim": 256},
    )
    registry.promote(model_name, version, stage="production")
    model = registry.load("sentiment_classifier", stage="production")
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Model version record
# ---------------------------------------------------------------------------

@dataclass
class ModelVersion:
    version: int
    model_name: str
    run_id: str
    stage: str = "staging"            # staging | production | archived
    registered_at: float = field(default_factory=time.time)
    metrics: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)
    description: str = ""


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class ModelRegistry:
    """
    Filesystem-based model registry.

    In production, this would be backed by a database (MLflow Tracking Server,
    W&B Model Registry, etc.). This local version demonstrates the same concepts.
    """

    BASE_DIR = Path("registry")

    def __init__(self, base_dir: str = "registry"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Register
    # ------------------------------------------------------------------

    def register(
        self,
        model_name: str,
        model: nn.Module,
        run_id: str = "",
        metrics: dict = None,
        params: dict = None,
        description: str = "",
        tags: dict = None,
    ) -> ModelVersion:
        model_dir = self.base_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        versions = self._load_versions(model_name)
        next_version = max((v["version"] for v in versions), default=0) + 1

        version_dir = model_dir / f"v{next_version}"
        version_dir.mkdir(exist_ok=True)

        # Save model weights
        torch.save(model.state_dict(), version_dir / "model.pt")

        # Save full model architecture (if scriptable — fallback to state_dict only)
        try:
            scripted = torch.jit.script(model)
            scripted.save(str(version_dir / "model_scripted.pt"))
        except Exception:
            pass   # Not all models are scriptable

        # Build version record
        ver = ModelVersion(
            version=next_version,
            model_name=model_name,
            run_id=run_id,
            metrics=metrics or {},
            params=params or {},
            tags=tags or {},
            description=description,
        )

        with open(version_dir / "metadata.json", "w") as f:
            json.dump(asdict(ver), f, indent=2)

        # Update versions index
        versions.append(asdict(ver))
        self._save_versions(model_name, versions)

        print(f"[Registry] Registered {model_name} v{next_version} (stage=staging)")
        return ver

    # ------------------------------------------------------------------
    # Stage management
    # ------------------------------------------------------------------

    def promote(self, model_name: str, version: int, stage: str) -> None:
        """
        Move a version to a new stage.
        Promoting to 'production' automatically archives the previous production version.
        """
        assert stage in ("staging", "production", "archived")
        versions = self._load_versions(model_name)

        if stage == "production":
            # Archive current production
            for v in versions:
                if v["stage"] == "production":
                    v["stage"] = "archived"
                    print(f"  [Registry] Archived {model_name} v{v['version']}")

        for v in versions:
            if v["version"] == version:
                v["stage"] = stage
                # Sync metadata.json
                ver_dir = self.base_dir / model_name / f"v{version}"
                with open(ver_dir / "metadata.json", "w") as f:
                    json.dump(v, f, indent=2)
                print(f"[Registry] {model_name} v{version} → {stage}")
                break

        self._save_versions(model_name, versions)

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load(
        self,
        model_name: str,
        model_class: Optional[type] = None,
        version: Optional[int] = None,
        stage: Optional[str] = None,
    ) -> tuple[Optional[nn.Module], ModelVersion]:
        """
        Load model weights and metadata.

        If version is None and stage is None, loads the latest version.
        If stage is provided (e.g. 'production'), loads that stage's version.

        Returns (model, version_record). Model is None if model_class not provided.
        """
        versions = self._load_versions(model_name)
        if not versions:
            raise ValueError(f"No versions found for model '{model_name}'")

        # Filter and select
        if stage:
            candidates = [v for v in versions if v["stage"] == stage]
            if not candidates:
                raise ValueError(f"No version with stage='{stage}' for '{model_name}'")
            selected = candidates[-1]
        elif version is not None:
            candidates = [v for v in versions if v["version"] == version]
            if not candidates:
                raise ValueError(f"Version {version} not found for '{model_name}'")
            selected = candidates[0]
        else:
            selected = versions[-1]

        ver = ModelVersion(**selected)
        ver_dir = self.base_dir / model_name / f"v{ver.version}"

        model = None
        if model_class is not None:
            model = model_class(**ver.params)   # assumes params = constructor kwargs
            state = torch.load(ver_dir / "model.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            print(f"[Registry] Loaded {model_name} v{ver.version} ({ver.stage})")

        return model, ver

    # ------------------------------------------------------------------
    # Comparison
    # ------------------------------------------------------------------

    def compare(self, model_name: str, metric: str = "val_loss") -> None:
        versions = self._load_versions(model_name)
        if not versions:
            print(f"No versions for '{model_name}'")
            return

        print(f"\n{'='*60}")
        print(f"  Model Registry: {model_name}")
        print(f"{'='*60}")
        print(f"  {'v':>4} {'stage':>12} {'run_id':>10} {metric:>12}")
        print(f"  {'─'*50}")

        for v in sorted(versions, key=lambda x: x["version"]):
            score = v.get("metrics", {}).get(metric, float("nan"))
            score_str = f"{score:.4f}" if isinstance(score, float) and not __import__("math").isnan(score) else "N/A"
            print(f"  v{v['version']:<3} {v['stage']:>12} {v['run_id']:>10} {score_str:>12}")

    def list_models(self) -> list[str]:
        return [d.name for d in self.base_dir.iterdir() if d.is_dir()]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _versions_path(self, model_name: str) -> Path:
        return self.base_dir / model_name / "versions.json"

    def _load_versions(self, model_name: str) -> list[dict]:
        path = self._versions_path(model_name)
        if not path.exists():
            return []
        return json.loads(path.read_text())

    def _save_versions(self, model_name: str, versions: list[dict]) -> None:
        path = self._versions_path(model_name)
        path.write_text(json.dumps(versions, indent=2))
