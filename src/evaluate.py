"""Evaluation metrics, SNN efficiency proxies, and Leave-One-Subject-Out (LOSO) CV."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.snn_model import LIFGestureSNN


@torch.no_grad()
def evaluate_model(
    model: LIFGestureSNN,
    x_spikes: np.ndarray,
    y_true: np.ndarray,
    device: str | torch.device = "cpu",
    batch_size: int = 64,
    num_classes: int | None = None,
) -> Dict[str, Any]:
    """Compute classification metrics, average hidden spike count, and latency (ms/sample).

    Args:
        x_spikes: Time-first array ``(T, N, C)``.
        y_true: Integer labels ``(N,)``.
    """
    model.eval()
    device = torch.device(device)
    n_samples = int(x_spikes.shape[1])
    if n_samples == 0:
        raise ValueError("Cannot evaluate on an empty spike array.")

    preds_all: List[np.ndarray] = []
    total_hidden_spikes = 0.0
    total_output_spikes = 0.0

    start = time.perf_counter()
    for i in range(0, n_samples, batch_size):
        bx = torch.from_numpy(x_spikes[:, i : i + batch_size, :].astype(np.float32)).to(device)
        spk_out, _, hid_spikes = model(bx)
        counts = spk_out.sum(dim=0)  # (B, num_classes)
        preds_all.append(counts.argmax(dim=1).cpu().numpy())
        total_hidden_spikes += float(hid_spikes.item())
        total_output_spikes += float(counts.sum().item())
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    y_pred = np.concatenate(preds_all, axis=0)
    labels = list(range(num_classes)) if num_classes is not None else sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "avg_spikes": float((total_hidden_spikes + total_output_spikes) / n_samples),
        "avg_hidden_spikes": float(total_hidden_spikes / n_samples),
        "latency_ms": float(elapsed_ms / n_samples),
        "confusion_matrix": cm.tolist(),
        "y_pred": y_pred.tolist(),
    }


def predict_single_window(
    model: LIFGestureSNN,
    x_spike_window: np.ndarray,
    device: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Run inference on one spike-encoded window ``(T, 1, C)`` or ``(T, C)``."""
    model.eval()
    device = torch.device(device)
    if x_spike_window.ndim == 2:
        x_spike_window = x_spike_window[:, None, :]

    with torch.no_grad():
        bx = torch.from_numpy(x_spike_window.astype(np.float32)).to(device)
        t0 = time.perf_counter()
        spk_out, _, hid_spikes = model(bx)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        counts = spk_out.sum(dim=0)[0].cpu().numpy()  # (num_classes,)
        total_out = float(counts.sum())
        if total_out > 0:
            probs = counts / total_out
        else:
            probs = np.full_like(counts, 1.0 / len(counts), dtype=np.float32)

        pred_idx = int(np.argmax(counts))
        return {
            "pred_idx": pred_idx,
            "confidence": float(probs[pred_idx]),
            "spike_counts_per_class": counts.astype(int).tolist(),
            "total_spikes": int(round(float(hid_spikes.item()) + total_out)),
            "latency_ms": float(latency_ms),
        }


def run_loso_cv(
    subject_spikes: Dict[str, np.ndarray],
    subject_labels: Dict[str, np.ndarray],
    train_fn: Callable[[np.ndarray, np.ndarray], LIFGestureSNN],
    device: str | torch.device = "cpu",
    num_classes: int = 5,
) -> Dict[str, Any]:
    """Leave-One-Subject-Out (LOSO) cross-validation.

    In each fold, one subject is held out entirely for testing while the model
    trains on all remaining subjects — proving generalization to unseen users.
    """
    subject_ids = sorted(subject_spikes.keys())
    if len(subject_ids) < 2:
        raise ValueError("LOSO cross-validation requires at least 2 subjects.")

    per_subject: List[Dict[str, Any]] = []
    for test_sid in subject_ids:
        train_x_list = [subject_spikes[s] for s in subject_ids if s != test_sid]
        train_y_list = [subject_labels[s] for s in subject_ids if s != test_sid]

        x_tr = np.concatenate(train_x_list, axis=1)  # concat along sample axis (T, N, C)
        y_tr = np.concatenate(train_y_list, axis=0)
        x_te = subject_spikes[test_sid]
        y_te = subject_labels[test_sid]

        model = train_fn(x_tr, y_tr)
        metrics = evaluate_model(model, x_te, y_te, device=device, num_classes=num_classes)
        per_subject.append(
            {
                "subject": test_sid,
                "accuracy": round(metrics["accuracy"], 4),
                "macro_f1": round(metrics["macro_f1"], 4),
                "avg_spikes": round(metrics["avg_spikes"], 2),
                "latency_ms": round(metrics["latency_ms"], 3),
            }
        )

    mean_acc = float(np.mean([r["accuracy"] for r in per_subject]))
    mean_f1 = float(np.mean([r["macro_f1"] for r in per_subject]))
    return {
        "mean_accuracy": round(mean_acc, 4),
        "mean_macro_f1": round(mean_f1, 4),
        "per_subject": per_subject,
    }
