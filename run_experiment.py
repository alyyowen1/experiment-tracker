"""
run_experiment.py — Full example wiring Trainer + ExperimentTracker + Registry.

Trains a multi-layer MLP on a synthetic classification task.
Run:
  python run_experiment.py --mode train
  python run_experiment.py --mode search
  python run_experiment.py --mode compare
"""

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from trainer import (
    Trainer, TrainerConfig,
    EarlyStoppingCallback, CheckpointCallback,
    LRSchedulerCallback, GradientMonitorCallback, ConsoleLoggerCallback,
)
from experiment_tracker import ExperimentTracker, ExperimentBrowser
from model_registry import ModelRegistry
from hparam_search import GridSearch, RandomSearch, LogUniform, Choice, run_search


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_layers: int, dropout: float, n_classes: int):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def make_dataset(n_samples: int = 5000, input_dim: int = 32, n_classes: int = 5):
    """Synthetic Gaussian blobs classification dataset."""
    torch.manual_seed(42)
    X = torch.randn(n_samples, input_dim)
    # Give each class a different mean
    y = torch.randint(0, n_classes, (n_samples,))
    for c in range(n_classes):
        mask = y == c
        X[mask] += torch.randn(input_dim) * 0.5
    return TensorDataset(X, y)


def get_loaders(batch_size: int = 128):
    dataset = make_dataset()
    n_val = int(0.2 * len(dataset))
    train_set, val_set = random_split(dataset, [len(dataset) - n_val, n_val])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Single training run
# ---------------------------------------------------------------------------

def train_run(config: dict, epochs: int = 40, experiment_name: str = "mlp_classifier"):
    exp = ExperimentTracker(experiment_name)
    exp.log_params(config)
    exp.set_tag("dataset", "synthetic_blobs")

    model = MLP(
        input_dim=32,
        hidden_dim=config["hidden_dim"],
        n_layers=config["n_layers"],
        dropout=config["dropout"],
        n_classes=5,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config.get("weight_decay", 1e-4)
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    train_loader, val_loader = get_loaders(batch_size=config.get("batch_size", 128))

    trainer_cfg = TrainerConfig(
        epochs=epochs,
        grad_clip=1.0,
        mixed_precision=False,
    )

    callbacks = [
        EarlyStoppingCallback(patience=7, min_delta=1e-4),
        CheckpointCallback(checkpoint_dir=f"checkpoints/{exp.run_id}", keep_n=2),
        LRSchedulerCallback(scheduler),
        GradientMonitorCallback(log_every_n_steps=50, experiment=exp),
        ConsoleLoggerCallback(),
    ]

    trainer = Trainer(model, optimizer, loss_fn, trainer_cfg, callbacks, experiment=exp)
    state = trainer.fit(train_loader, val_loader)

    # Register in model registry
    registry = ModelRegistry()
    ver = registry.register(
        model_name="mlp_classifier",
        model=model,
        run_id=exp.run_id,
        metrics={"val_loss": state.val_loss, **state.metrics},
        params=config,
        description=f"MLP hidden={config['hidden_dim']} layers={config['n_layers']}",
    )

    # Auto-promote if it's the best so far
    registry.compare("mlp_classifier")

    return state, ver


# ---------------------------------------------------------------------------
# Hyperparameter search
# ---------------------------------------------------------------------------

def run_hparam_search(mode: str = "random"):
    space = {
        "lr": LogUniform(1e-4, 1e-2),
        "hidden_dim": Choice([64, 128, 256]),
        "n_layers": Choice([2, 3, 4]),
        "dropout": [0.1, 0.2, 0.3],
        "batch_size": [64, 128],
        "weight_decay": LogUniform(1e-5, 1e-3),
    }

    if mode == "grid":
        # Only use lists for grid (no samplers)
        grid_space = {
            "lr": [1e-3, 3e-4],
            "hidden_dim": [128, 256],
            "n_layers": [2, 3],
            "dropout": [0.1, 0.2],
        }
        searcher = GridSearch(grid_space)
    else:
        searcher = RandomSearch(space, n_trials=8, seed=0)

    def build_fn(config):
        model = MLP(32, config["hidden_dim"], config["n_layers"], config["dropout"], 5)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                                      weight_decay=config.get("weight_decay", 1e-4))
        loss_fn = nn.CrossEntropyLoss()
        train_loader, val_loader = get_loaders(config.get("batch_size", 128))
        return model, optimizer, loss_fn, train_loader, val_loader

    results = run_search(
        searcher,
        build_fn,
        experiment_name="mlp_hparam_search",
        epochs_per_trial=15,
    )

    print("\nTop 3 configs:")
    for r in results[:3]:
        print(f"  score={r.score:.4f} | {r.config}")


# ---------------------------------------------------------------------------
# Compare runs and promote best
# ---------------------------------------------------------------------------

def compare_and_promote():
    registry = ModelRegistry()
    if "mlp_classifier" not in registry.list_models():
        print("No models registered yet. Run: python run_experiment.py --mode train")
        return

    registry.compare("mlp_classifier", metric="val_loss")

    # Promote the best version to production
    from model_registry import ModelVersion
    versions_raw = registry._load_versions("mlp_classifier")
    if not versions_raw:
        return

    best = min(versions_raw, key=lambda v: v.get("metrics", {}).get("val_loss", float("inf")))
    registry.promote("mlp_classifier", best["version"], stage="production")

    # Load it back
    model, ver = registry.load(
        "mlp_classifier",
        model_class=lambda **kw: MLP(32, kw["hidden_dim"], kw["n_layers"], kw["dropout"], 5),
        stage="production",
    )
    print(f"\nProduction model loaded: v{ver.version} | metrics={ver.metrics}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ML Training System Demo")
    parser.add_argument("--mode", choices=["train", "search", "compare"], default="train")
    parser.add_argument("--search_type", choices=["random", "grid"], default="random")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    if args.mode == "train":
        config = {
            "lr": 1e-3,
            "hidden_dim": 256,
            "n_layers": 3,
            "dropout": 0.2,
            "batch_size": 128,
            "weight_decay": 1e-4,
        }
        print(f"\nTraining with config: {config}\n")
        state, ver = train_run(config, epochs=args.epochs)
        print(f"\nDone. Final val_loss={state.val_loss:.4f} | registered as v{ver.version}")

    elif args.mode == "search":
        run_hparam_search(mode=args.search_type)

    elif args.mode == "compare":
        compare_and_promote()


if __name__ == "__main__":
    main()
