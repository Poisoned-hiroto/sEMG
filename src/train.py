"""Training utilities and checkpoint saving for LIFGestureSNN."""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import evaluate_model
from src.snn_model import LIFGestureSNN


def get_device() -> torch.device:
    """Use CUDA GPU (e.g. Google Colab) if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloader(
    x_spikes: np.ndarray,
    y_labels: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
) -> DataLoader:
    """Wrap time-first spike arrays ``(T, N, C)`` into a batch-first DataLoader."""
    # Transpose (T, N, C) -> (N, T, C) so TensorDataset slices cleanly by sample.
    x_bf = np.transpose(x_spikes, (1, 0, 2)).astype(np.float32)
    ds = TensorDataset(
        torch.from_numpy(x_bf),
        torch.from_numpy(y_labels.astype(np.int64)),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    hidden_size: int = 64,
    beta: float = 0.90,
    threshold: float = 1.0,
    lr: float = 1e-3,
    epochs: int = 18,
    batch_size: int = 32,
    num_classes: int = 5,
    sparsity_lambda: float = 0.0,
    seed: int = 42,
    device: torch.device | None = None,
    verbose: bool = True,
) -> Tuple[LIFGestureSNN, Dict[str, Any]]:
    """Train a ``LIFGestureSNN`` using summed output spike counts + CrossEntropyLoss.

    Args:
        x_train: Time-first spike array of shape ``(T, N_train, C)``.
        y_train: Integer labels of shape ``(N_train,)``.
        sparsity_lambda: Optional penalty discouraging excessive hidden spikes.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or get_device()
    input_size = int(x_train.shape[2])

    model = LIFGestureSNN(
        input_size=input_size,
        hidden_size=hidden_size,
        num_classes=num_classes,
        beta=beta,
        threshold=threshold,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_dataloader(x_train, y_train, batch_size=batch_size, shuffle=True)

    history: Dict[str, list] = {"train_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for bx, by in train_loader:
            # Convert batch (B, T, C) back to time-first (T, B, C) for snnTorch
            bx = bx.permute(1, 0, 2).to(device)
            by = by.to(device)

            optimizer.zero_grad()
            spk_out, mem_out, hid_spikes = model(bx)
            # Combine spike count + final membrane slightly for smoother gradients early on
            logits = spk_out.sum(dim=0) + 0.1 * mem_out[-1]
            loss = criterion(logits, by)
            if sparsity_lambda > 0.0:
                avg_spikes = hid_spikes / max(1, by.size(0))
                loss = loss + sparsity_lambda * avg_spikes

            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * by.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == by).sum().item())
            total += int(by.size(0))

        epoch_loss = running_loss / max(1, total)
        epoch_acc = correct / max(1, total)
        history["train_loss"].append(round(epoch_loss, 4))
        history["train_acc"].append(round(epoch_acc, 4))

        val_msg = ""
        if x_val is not None and y_val is not None and len(y_val) > 0:
            val_metrics = evaluate_model(model, x_val, y_val, device=device)
            history["val_acc"].append(round(val_metrics["accuracy"], 4))
            val_msg = f" | val_acc={val_metrics['accuracy']:.3f} | spikes={val_metrics['avg_spikes']:.1f}"

        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(f"Epoch {epoch:02d}/{epochs} | loss={epoch_loss:.4f} | train_acc={epoch_acc:.3f}{val_msg}")

    return model, history


def save_checkpoint(
    path: str,
    model: LIFGestureSNN,
    scaler_mean: np.ndarray | None = None,
    scaler_std: np.ndarray | None = None,
    encoding: str = "rate",
    num_steps: int = 25,
    extra: Dict[str, Any] | None = None,
) -> None:
    """Save trained SNN weights, architecture config, and preprocessing metadata."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload: Dict[str, Any] = {
        "config": model.get_config(),
        "state_dict": model.state_dict(),
        "encoding": encoding,
        "num_steps": int(num_steps),
    }
    if scaler_mean is not None and scaler_std is not None:
        payload["scaler_mean"] = np.asarray(scaler_mean, dtype=np.float32)
        payload["scaler_std"] = np.asarray(scaler_std, dtype=np.float32)
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)
