# ML Training Infrastructure

A production-pattern training system covering the **training side** of ML engineering: custom training loops, callbacks, experiment tracking, hyperparameter search, and a model registry. Pure PyTorch + stdlib — no MLflow or W&B dependency.

## Architecture

```
run_experiment.py
  └── Trainer (trainer.py)
        ├── Callbacks
        │     ├── EarlyStoppingCallback
        │     ├── CheckpointCallback
        │     ├── LRSchedulerCallback
        │     ├── GradientMonitorCallback
        │     └── ConsoleLoggerCallback
        └── ExperimentTracker (experiment_tracker.py)

hparam_search.py
  ├── GridSearch
  ├── RandomSearch
  └── run_search()  →  Trainer per trial

model_registry.py
  └── register / promote / load / compare
```

## Files

| File | Purpose |
|---|---|
| `trainer.py` | Generic training loop, callback system, mixed precision, grad clipping |
| `experiment_tracker.py` | Local run tracking (params, metrics, artifacts), leaderboard |
| `hparam_search.py` | Grid + random search with samplers (LogUniform, Choice) |
| `model_registry.py` | Model versioning, stage promotion (staging → production) |
| `run_experiment.py` | End-to-end example: MLP on synthetic data |

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Single training run
python run_experiment.py --mode train --epochs 40

# Random hyperparameter search (8 trials)
python run_experiment.py --mode search --search_type random

# Grid search
python run_experiment.py --mode search --search_type grid

# Compare all registered versions, promote best to production
python run_experiment.py --mode compare
```

## Key concepts demonstrated

### Callback system
All training side-effects are callbacks — no logic leaks into the loop itself. Add a new callback without touching `Trainer`. Pattern borrowed from Keras but framework-agnostic.

```python
class MyCallback(Callback):
    def on_epoch_end(self, state: TrainState, **kw):
        if state.val_loss < threshold:
            notify_slack(state.val_loss)
```

### Mixed precision
Enabled automatically on CUDA via `torch.amp`. The `GradScaler` handles loss scaling to prevent underflow with float16 gradients. Falls back gracefully to float32 on CPU.

### Gradient monitoring
`GradientMonitorCallback` computes per-layer L2 gradient norms every N steps. Diagnosing vanishing gradients (`norm ≈ 0`) or exploding gradients (`norm >> 1`) is a core debugging skill.

### Experiment tracking
Every run is a directory with `params.json`, append-only `metrics.jsonl`, and an `artifacts/` folder. This is exactly what MLflow does locally. `ExperimentBrowser` reads across runs for comparison.

### Hyperparameter search
`LogUniform` sampler for learning rates (the standard approach — most LR sweeps are done in log space). `GridSearch` for small discrete spaces, `RandomSearch` for larger mixed spaces. Research shows random search outperforms grid search in high dimensions (Bergstra & Bengio, 2012).

### Model registry
Version-controlled model storage with stage promotion. The pattern `staging → production → archived` mirrors MLflow Model Registry and Sagemaker Model Registry. `register()` stores weights + metadata; `load(stage="production")` fetches the current production model.

## Extensions to explore

- **Optuna integration** — replace `RandomSearch` with Optuna's TPE sampler for Bayesian optimization
- **Distributed training** — wrap `Trainer` with `torch.nn.parallel.DistributedDataParallel`
- **Profiling** — add `torch.profiler.profile` as a callback to find bottlenecks
- **Learning rate finder** — implement the LR range test (Smith 2017) as a callback
- **Gradient accumulation** — accumulate gradients over N batches for large effective batch sizes without increasing GPU memory
- **Remote registry** — swap the filesystem registry for S3 + DynamoDB
