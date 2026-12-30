"""Hyperparameter optimization for LIFGestureSNN using Optuna (Bayesian) or PSO.

Tunes the key SNN knobs from the project specification:
  - ``beta`` (membrane leak factor, e.g. 0.70 - 0.98)
  - ``threshold`` (firing threshold V_th, e.g. 0.50 - 1.80)
  - ``lr`` (learning rate, log-scale 3e-4 - 5e-3)
  - ``hidden_size`` (hidden LIF neurons, e.g. 32 - 128)

Objective balances high **Macro-F1** with **low total spike count** so optimization
improves accuracy AND cuts compute / energy cost at the same time.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch

from src.evaluate import evaluate_model
from src.train import get_device, train_model


def _score_metrics(metrics: Dict[str, Any], sparsity_penalty: float = 0.00015) -> float:
    """Higher is better: Macro-F1 minus a gentle penalty for excessive spikes."""
    return float(metrics["macro_f1"] - sparsity_penalty * metrics["avg_spikes"])


def run_optuna_optimization(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 20,
    epochs_per_trial: int = 12,
    num_classes: int = 5,
    sparsity_penalty: float = 0.00015,
    seed: int = 42,
    device: torch.device | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run Bayesian Optimization via Optuna (TPE sampler).

    Returns:
        best_params: Dict with best ``beta``, ``threshold``, ``lr``, ``hidden_size``.
        summary: Dict containing best score, metrics, and trial history.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    device = device or get_device()
    trial_logs = []

    def objective(trial: "optuna.Trial") -> float:
        params = {
            "beta": trial.suggest_float("beta", 0.70, 0.98),
            "threshold": trial.suggest_float("threshold", 0.50, 1.80),
            "lr": trial.suggest_float("lr", 3e-4, 5e-3, log=True),
            "hidden_size": trial.suggest_categorical("hidden_size", [32, 48, 64, 96, 128]),
        }
        model, _ = train_model(
            x_train,
            y_train,
            hidden_size=params["hidden_size"],
            beta=params["beta"],
            threshold=params["threshold"],
            lr=params["lr"],
            epochs=epochs_per_trial,
            num_classes=num_classes,
            seed=seed + trial.number,
            device=device,
            verbose=False,
        )
        metrics = evaluate_model(model, x_val, y_val, device=device)
        score = _score_metrics(metrics, sparsity_penalty=sparsity_penalty)
        trial_logs.append(
            {
                "trial": trial.number,
                "score": round(score, 4),
                "accuracy": round(metrics["accuracy"], 4),
                "macro_f1": round(metrics["macro_f1"], 4),
                "avg_spikes": round(metrics["avg_spikes"], 2),
                **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in params.items()},
            }
        )
        return score

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    best_params = {
        "beta": round(float(study.best_params["beta"]), 4),
        "threshold": round(float(study.best_params["threshold"]), 4),
        "lr": float(study.best_params["lr"]),
        "hidden_size": int(study.best_params["hidden_size"]),
    }
    summary = {
        "method": "Optuna (Bayesian TPE)",
        "n_trials": n_trials,
        "best_score": round(float(study.best_value), 4),
        "best_params": best_params,
        "trials": trial_logs,
    }
    return best_params, summary


def run_pso_optimization(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    n_particles: int = 6,
    n_iters: int = 4,
    epochs_per_eval: int = 10,
    num_classes: int = 5,
    sparsity_penalty: float = 0.00015,
    seed: int = 42,
    device: torch.device | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Lightweight Particle Swarm Optimization (PSO) over ``[beta, threshold, log10_lr, hidden_size]``.

    Implemented in pure NumPy so no extra PSO package is required.
    """
    rng = np.random.default_rng(seed)
    device = device or get_device()

    # Bounds: [beta, threshold, log10(lr), hidden_size]
    low = np.array([0.70, 0.50, np.log10(3e-4), 32.0], dtype=np.float64)
    high = np.array([0.98, 1.80, np.log10(5e-3), 128.0], dtype=np.float64)
    dim = len(low)

    pos = rng.uniform(low, high, size=(n_particles, dim))
    vel = np.zeros_like(pos)

    pbest_pos = pos.copy()
    pbest_score = np.full(n_particles, -np.inf)
    gbest_pos = pos[0].copy()
    gbest_score = -np.inf
    history = []

    w, c1, c2 = 0.6, 1.4, 1.4

    for it in range(n_iters):
        for i in range(n_particles):
            beta = float(pos[i, 0])
            threshold = float(pos[i, 1])
            lr = float(10.0 ** pos[i, 2])
            hidden = int(round(pos[i, 3] / 16.0) * 16)
            hidden = max(32, min(128, hidden))

            model, _ = train_model(
                x_train,
                y_train,
                hidden_size=hidden,
                beta=beta,
                threshold=threshold,
                lr=lr,
                epochs=epochs_per_eval,
                num_classes=num_classes,
                seed=seed + it * n_particles + i,
                device=device,
                verbose=False,
            )
            metrics = evaluate_model(model, x_val, y_val, device=device)
            score = _score_metrics(metrics, sparsity_penalty=sparsity_penalty)
            history.append(
                {
                    "iter": it,
                    "particle": i,
                    "score": round(score, 4),
                    "accuracy": round(metrics["accuracy"], 4),
                    "macro_f1": round(metrics["macro_f1"], 4),
                    "avg_spikes": round(metrics["avg_spikes"], 2),
                }
            )

            if score > pbest_score[i]:
                pbest_score[i] = score
                pbest_pos[i] = pos[i].copy()
            if score > gbest_score:
                gbest_score = score
                gbest_pos = pos[i].copy()

        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (gbest_pos - pos)
        pos = np.clip(pos + vel, low, high)

    best_params = {
        "beta": round(float(gbest_pos[0]), 4),
        "threshold": round(float(gbest_pos[1]), 4),
        "lr": float(10.0 ** gbest_pos[2]),
        "hidden_size": int(max(32, min(128, round(gbest_pos[3] / 16.0) * 16))),
    }
    summary = {
        "method": "Particle Swarm Optimization (PSO)",
        "n_particles": n_particles,
        "n_iters": n_iters,
        "best_score": round(float(gbest_score), 4),
        "best_params": best_params,
        "trials": history,
    }
    return best_params, summary
