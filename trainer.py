"""
trainer.py — Production-grade training loop with a callback system.

Design philosophy:
  - The Trainer owns the loop; all side-effects (logging, checkpointing,
    early stopping, LR scheduling) are handled by pluggable Callbacks.
  - Supports mixed-precision (torch.amp) and gradient clipping out of the box.
  - Works with any nn.Module + DataLoader pair.
"""

from __future__ import annotations

import time
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Any

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Training state — passed to every callback
# ---------------------------------------------------------------------------

@dataclass
class TrainState:
    epoch: int = 0
    global_step: int = 0
    train_loss: float = float("inf")
    val_loss: float = float("inf")
    best_val_loss: float = float("inf")
    metrics: dict[str, float] = field(default_factory=dict)
    should_stop: bool = False          # early stopping signal
    epoch_start_time: float = 0.0
    lr: float = 0.0


# ---------------------------------------------------------------------------
# Callback base + registry
# ---------------------------------------------------------------------------

class Callback(ABC):
    """Override any hook you need. All are no-ops by default."""

    def on_train_begin(self, state: TrainState, **kw): pass
    def on_epoch_begin(self, state: TrainState, **kw): pass
    def on_batch_end(self, state: TrainState, loss: float, **kw): pass
    def on_epoch_end(self, state: TrainState, **kw): pass
    def on_train_end(self, state: TrainState, **kw): pass


class CallbackList:
    def __init__(self, callbacks: list[Callback]):
        self.callbacks = callbacks

    def __getattr__(self, name: str):
        def caller(**kw):
            for cb in self.callbacks:
                getattr(cb, name)(**kw)
        return caller


# ---------------------------------------------------------------------------
# Built-in callbacks
# ---------------------------------------------------------------------------

class EarlyStoppingCallback(Callback):
    """
    Stops training when val_loss hasn't improved for `patience` epochs.
    Supports a minimum delta to avoid stopping on noise.
    """

    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self._wait = 0

    def on_epoch_end(self, state: TrainState, **kw):
        improvement = state.best_val_loss - state.val_loss
        if improvement > self.min_delta:
            state.best_val_loss = state.val_loss
            self._wait = 0
        else:
            self._wait += 1
            if self._wait >= self.patience:
                print(f"[EarlyStopping] No improvement for {self.patience} epochs. Stopping.")
                state.should_stop = True


class CheckpointCallback(Callback):
    """
    Saves model + optimizer state on improvement.
    Keeps the best checkpoint and optionally a rolling last-N.
    """

    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        save_last: bool = True,
        keep_n: int = 3,
    ):
        import os
        self.dir = checkpoint_dir
        self.save_last = save_last
        self.keep_n = keep_n
        self._history: list[str] = []
        os.makedirs(self.dir, exist_ok=True)

    def on_epoch_end(self, state: TrainState, model: nn.Module, optimizer, **kw):
        import os
        if state.val_loss <= state.best_val_loss:
            path = os.path.join(self.dir, "best.pt")
            torch.save({
                "epoch": state.epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss": state.val_loss,
                "metrics": state.metrics,
            }, path)
            print(f"  [Checkpoint] Best saved → {path} (val_loss={state.val_loss:.4f})")

        if self.save_last:
            path = os.path.join(self.dir, f"epoch_{state.epoch:04d}.pt")
            torch.save({"epoch": state.epoch, "model_state": model.state_dict()}, path)
            self._history.append(path)
            # Prune old checkpoints
            while len(self._history) > self.keep_n:
                old = self._history.pop(0)
                if os.path.exists(old):
                    os.remove(old)


class LRSchedulerCallback(Callback):
    """Wraps any torch.optim.lr_scheduler and steps it per epoch."""

    def __init__(self, scheduler, metric_name: Optional[str] = None):
        self.scheduler = scheduler
        self.metric_name = metric_name     # e.g. "val_loss" for ReduceLROnPlateau

    def on_epoch_end(self, state: TrainState, **kw):
        if self.metric_name:
            val = state.metrics.get(self.metric_name, state.val_loss)
            self.scheduler.step(val)
        else:
            self.scheduler.step()

        state.lr = self.scheduler.get_last_lr()[0]


class GradientMonitorCallback(Callback):
    """
    Tracks gradient norms per layer every N steps.
    Useful for diagnosing vanishing/exploding gradients.
    """

    def __init__(self, log_every_n_steps: int = 50, experiment=None):
        self.log_every = log_every_n_steps
        self.experiment = experiment    # ExperimentTracker, if available

    def on_batch_end(self, state: TrainState, loss: float, model: nn.Module = None, **kw):
        if model is None:
            return
        if state.global_step % self.log_every != 0:
            return

        total_norm = 0.0
        layer_norms = {}
        for name, p in model.named_parameters():
            if p.grad is not None:
                norm = p.grad.data.norm(2).item()
                layer_norms[name] = norm
                total_norm += norm ** 2
        total_norm = math.sqrt(total_norm)

        if self.experiment:
            self.experiment.log_metric("grad_norm_total", total_norm, step=state.global_step)
            for name, norm in layer_norms.items():
                self.experiment.log_metric(f"grad/{name}", norm, step=state.global_step)


class ConsoleLoggerCallback(Callback):
    def on_epoch_end(self, state: TrainState, **kw):
        elapsed = time.time() - state.epoch_start_time
        print(
            f"Epoch {state.epoch:4d} | "
            f"train_loss={state.train_loss:.4f} | "
            f"val_loss={state.val_loss:.4f} | "
            f"lr={state.lr:.2e} | "
            f"time={elapsed:.1f}s"
        )


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

@dataclass
class TrainerConfig:
    epochs: int = 50
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    grad_clip: float = 1.0          # max norm for gradient clipping (0 = disabled)
    mixed_precision: bool = True    # use torch.amp if on CUDA
    log_every_n_steps: int = 10


class Trainer:
    """
    Generic training loop. Decoupled from model architecture.

    Usage:
        trainer = Trainer(model, optimizer, loss_fn, config, callbacks=[...])
        trainer.fit(train_loader, val_loader)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: callable,
        config: TrainerConfig,
        callbacks: list[Callback] = None,
        experiment=None,             # ExperimentTracker instance
    ):
        self.model = model.to(config.device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.config = config
        self.cb = CallbackList(callbacks or [])
        self.experiment = experiment
        self.state = TrainState()

        # Mixed precision scaler
        self.use_amp = config.mixed_precision and config.device.startswith("cuda")
        self.scaler = GradScaler() if self.use_amp else None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, train_loader: DataLoader, val_loader: DataLoader):
        self.cb.on_train_begin(state=self.state)

        for epoch in range(1, self.config.epochs + 1):
            self.state.epoch = epoch
            self.state.epoch_start_time = time.time()
            self.cb.on_epoch_begin(state=self.state)

            # --- Training phase ---
            train_loss = self._run_epoch(train_loader, training=True)
            self.state.train_loss = train_loss

            # --- Validation phase ---
            val_loss, metrics = self._run_epoch(val_loader, training=False)
            self.state.val_loss = val_loss
            self.state.metrics.update(metrics)

            # Log to experiment tracker
            if self.experiment:
                self.experiment.log_metric("train_loss", train_loss, step=epoch)
                self.experiment.log_metric("val_loss", val_loss, step=epoch)
                for k, v in metrics.items():
                    self.experiment.log_metric(k, v, step=epoch)

            self.cb.on_epoch_end(
                state=self.state,
                model=self.model,
                optimizer=self.optimizer
            )

            if self.state.should_stop:
                break

        self.cb.on_train_end(state=self.state)
        if self.experiment:
            self.experiment.finish()

        return self.state

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_epoch(
        self,
        loader: DataLoader,
        training: bool
    ) -> tuple[float, dict]:
        self.model.train(training)
        total_loss = 0.0
        n_batches = 0
        all_preds, all_targets = [], []

        ctx = torch.enable_grad if training else torch.no_grad

        with ctx():
            for batch in loader:
                inputs, targets = self._unpack_batch(batch)

                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                if self.use_amp and training:
                    with autocast():
                        outputs = self.model(inputs)
                        loss = self.loss_fn(outputs, targets)
                    self.scaler.scale(loss).backward()
                    if self.config.grad_clip > 0:
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.config.grad_clip
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    outputs = self.model(inputs)
                    loss = self.loss_fn(outputs, targets)
                    if training:
                        loss.backward()
                        if self.config.grad_clip > 0:
                            nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.config.grad_clip
                            )
                        self.optimizer.step()

                total_loss += loss.item()
                n_batches += 1

                if training:
                    self.state.global_step += 1
                    self.cb.on_batch_end(
                        state=self.state,
                        loss=loss.item(),
                        model=self.model
                    )

                # Collect for metrics
                with torch.no_grad():
                    all_preds.append(outputs.detach().cpu())
                    all_targets.append(targets.detach().cpu())

        avg_loss = total_loss / max(n_batches, 1)
        metrics = {}
        if not training:
            metrics = self._compute_metrics(
                torch.cat(all_preds), torch.cat(all_targets)
            )
        return avg_loss, metrics

    def _unpack_batch(self, batch) -> tuple:
        """Handles (inputs, targets) tuples or dict batches."""
        device = self.config.device
        if isinstance(batch, (list, tuple)):
            return batch[0].to(device), batch[1].to(device)
        if isinstance(batch, dict):
            x = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            y = batch["labels"].to(device)
            return x, y
        raise ValueError(f"Unsupported batch type: {type(batch)}")

    def _compute_metrics(self, preds: torch.Tensor, targets: torch.Tensor) -> dict:
        """Override or extend this for task-specific metrics."""
        if preds.shape[-1] > 1:
            # Classification
            pred_classes = preds.argmax(dim=-1)
            acc = (pred_classes == targets).float().mean().item()
            return {"val_accuracy": acc}
        else:
            # Regression — MAE
            mae = (preds.squeeze() - targets.float()).abs().mean().item()
            return {"val_mae": mae}
