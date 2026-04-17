"""
hparam_search.py — Grid search and random search over hyperparameter spaces.

Designed to integrate cleanly with Trainer + ExperimentTracker.
Each trial runs as its own tracked experiment run.

Usage:
    space = {
        "lr": [1e-4, 1e-3, 3e-3],
        "dropout": [0.1, 0.3],
        "hidden_dim": [128, 256],
    }
    searcher = GridSearch(space)
    # or: searcher = RandomSearch(space, n_trials=10)

    for config in searcher:
        model = build_model(**config)
        run(model, config)
        searcher.report(config, val_loss)

    best = searcher.best()
"""

from __future__ import annotations

import itertools
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Iterator


# ---------------------------------------------------------------------------
# Parameter samplers for random search
# ---------------------------------------------------------------------------

class LogUniform:
    """Sample from log-uniform distribution — ideal for learning rates."""
    def __init__(self, low: float, high: float):
        self.low = math.log(low)
        self.high = math.log(high)

    def sample(self) -> float:
        return math.exp(random.uniform(self.low, self.high))

    def __repr__(self):
        return f"LogUniform({math.exp(self.low):.0e}, {math.exp(self.high):.0e})"


class Uniform:
    def __init__(self, low: float, high: float):
        self.low, self.high = low, high

    def sample(self) -> float:
        return random.uniform(self.low, self.high)

    def __repr__(self):
        return f"Uniform({self.low}, {self.high})"


class Choice:
    def __init__(self, options: list):
        self.options = options

    def sample(self):
        return random.choice(self.options)

    def __repr__(self):
        return f"Choice({self.options})"


# ---------------------------------------------------------------------------
# Trial result
# ---------------------------------------------------------------------------

@dataclass
class TrialResult:
    config: dict[str, Any]
    score: float           # lower = better (val_loss)
    duration_s: float = 0.0
    run_id: str = ""
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

class GridSearch:
    """
    Exhaustive grid over discrete hyperparameter values.
    Values must be lists — no samplers allowed.
    """

    def __init__(self, space: dict[str, list]):
        self.space = space
        self._results: list[TrialResult] = []
        self._configs = list(self._build_grid())
        self._idx = 0
        print(f"[GridSearch] {len(self._configs)} configurations to try.")

    def _build_grid(self) -> Iterator[dict]:
        keys = list(self.space.keys())
        values = list(self.space.values())
        for combo in itertools.product(*values):
            yield dict(zip(keys, combo))

    def __iter__(self):
        return iter(self._configs)

    def __len__(self):
        return len(self._configs)

    def report(self, config: dict, score: float, run_id: str = "", **extra) -> None:
        self._results.append(TrialResult(config=config, score=score, run_id=run_id, extra=extra))
        print(f"  [GridSearch] Trial done: score={score:.4f} | config={_fmt(config)}")

    def best(self) -> TrialResult | None:
        if not self._results:
            return None
        return min(self._results, key=lambda r: r.score)

    def summary(self) -> list[TrialResult]:
        return sorted(self._results, key=lambda r: r.score)


# ---------------------------------------------------------------------------
# Random search
# ---------------------------------------------------------------------------

class RandomSearch:
    """
    Random sampling from a mixed space (lists or sampler objects).
    Statistically more efficient than grid search when the space is large.
    """

    def __init__(self, space: dict[str, Any], n_trials: int = 20, seed: int = 42):
        self.space = space
        self.n_trials = n_trials
        self._results: list[TrialResult] = []
        random.seed(seed)
        print(f"[RandomSearch] {n_trials} random trials. Space: {_fmt(space)}")

    def _sample_config(self) -> dict:
        config = {}
        for key, dist in self.space.items():
            if hasattr(dist, "sample"):
                config[key] = dist.sample()
            elif isinstance(dist, list):
                config[key] = random.choice(dist)
            else:
                config[key] = dist    # constant
        return config

    def __iter__(self):
        for _ in range(self.n_trials):
            yield self._sample_config()

    def __len__(self):
        return self.n_trials

    def report(self, config: dict, score: float, run_id: str = "", **extra) -> None:
        self._results.append(TrialResult(config=config, score=score, run_id=run_id, extra=extra))
        print(f"  [RandomSearch] Trial done: score={score:.4f} | config={_fmt(config)}")

    def best(self) -> TrialResult | None:
        if not self._results:
            return None
        return min(self._results, key=lambda r: r.score)

    def summary(self) -> list[TrialResult]:
        return sorted(self._results, key=lambda r: r.score)


# ---------------------------------------------------------------------------
# Search runner — wires searcher + trainer together
# ---------------------------------------------------------------------------

def run_search(
    searcher,
    build_fn: callable,
    experiment_name: str,
    epochs_per_trial: int = 10,
    verbose: bool = True,
):
    """
    Runs all trials in a searcher.

    build_fn(config) must return (model, optimizer, loss_fn, train_loader, val_loader).
    """
    from trainer import Trainer, TrainerConfig, EarlyStoppingCallback, ConsoleLoggerCallback
    from experiment_tracker import ExperimentTracker

    results = []
    for i, config in enumerate(searcher):
        print(f"\n{'─'*60}")
        print(f"Trial {i+1}/{len(searcher)} | config={_fmt(config)}")
        print(f"{'─'*60}")

        exp = ExperimentTracker(experiment_name)
        exp.log_params(config)

        try:
            model, optimizer, loss_fn, train_loader, val_loader = build_fn(config)

            trainer_cfg = TrainerConfig(
                epochs=epochs_per_trial,
                grad_clip=config.get("grad_clip", 1.0),
                mixed_precision=False,   # keep trials fast
            )
            callbacks = [
                EarlyStoppingCallback(patience=3),
                ConsoleLoggerCallback() if verbose else None,
            ]
            callbacks = [c for c in callbacks if c is not None]

            t0 = time.time()
            trainer = Trainer(model, optimizer, loss_fn, trainer_cfg, callbacks, experiment=exp)
            state = trainer.fit(train_loader, val_loader)
            duration = time.time() - t0

            score = state.val_loss
            exp.finish()
            searcher.report(config, score, run_id=exp.run_id, duration_s=duration)

        except Exception as e:
            print(f"  [Trial FAILED] {e}")
            exp.fail()
            searcher.report(config, float("inf"), run_id=exp.run_id)

    best = searcher.best()
    if best:
        print(f"\n[Search] Best config: {_fmt(best.config)} | score={best.score:.4f}")
    return searcher.summary()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt(d: dict) -> str:
    return " ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items())
