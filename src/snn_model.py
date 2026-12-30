"""Event-based Leaky Integrate-and-Fire (LIF) Spiking Neural Network using snnTorch.

Neuron update equations (per time step t):
  U[t] = beta * U[t-1] + W * X[t]     (leak + integrate incoming spikes)
  S[t] = 1 if U[t] >= V_th else 0     (fire when threshold reached)
  U[t] = U[t] - S[t] * V_th           (subtract reset)

Uses a smooth surrogate gradient (fast sigmoid) during backpropagation so PyTorch
can train the sharp 0/1 spiking threshold end-to-end.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class LIFGestureSNN(nn.Module):
    """Two-layer LIF Spiking Neural Network for sEMG hand-gesture classification."""

    def __init__(
        self,
        input_size: int = 12,
        hidden_size: int = 64,
        num_classes: int = 5,
        beta: float = 0.90,
        threshold: float = 1.0,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_classes = int(num_classes)
        self.beta = float(beta)
        self.threshold = float(threshold)

        spike_grad = surrogate.fast_sigmoid(slope=25)

        self.fc1 = nn.Linear(self.input_size, self.hidden_size)
        self.lif1 = snn.Leaky(
            beta=self.beta,
            threshold=self.threshold,
            spike_grad=spike_grad,
            init_hidden=False,
        )
        self.drop = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(self.hidden_size, self.num_classes)
        self.lif2 = snn.Leaky(
            beta=self.beta,
            threshold=self.threshold,
            spike_grad=spike_grad,
            init_hidden=False,
        )

    def forward(self, x_spikes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the SNN over a time-first binary spike tensor.

        Args:
            x_spikes: Tensor of shape ``(num_steps, batch_size, input_size)``.

        Returns:
            spk_out: Output spikes of shape ``(num_steps, batch_size, num_classes)``.
            mem_out: Output membrane potentials of shape ``(num_steps, batch_size, num_classes)``.
            hidden_spikes_total: Scalar tensor counting total hidden-layer spikes fired
                (used as the software energy/efficiency proxy!).
        """
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        spk_rec = []
        mem_rec = []
        hidden_spike_count = torch.zeros((), device=x_spikes.device, dtype=x_spikes.dtype)

        num_steps = x_spikes.size(0)
        for step in range(num_steps):
            cur1 = self.fc1(x_spikes[step])
            spk1, mem1 = self.lif1(cur1, mem1)
            hidden_spike_count = hidden_spike_count + spk1.sum()

            cur2 = self.fc2(self.drop(spk1))
            spk2, mem2 = self.lif2(cur2, mem2)
            spk_rec.append(spk2)
            mem_rec.append(mem2)

        return torch.stack(spk_rec, dim=0), torch.stack(mem_rec, dim=0), hidden_spike_count

    def get_config(self) -> dict:
        """Return architecture config needed to rebuild the model when loading .pt weights."""
        return {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "num_classes": self.num_classes,
            "beta": self.beta,
            "threshold": self.threshold,
        }


def load_snn_checkpoint(path: str, device: str | torch.device = "cpu") -> Tuple[LIFGestureSNN, dict]:
    """Rebuild and load a saved ``LIFGestureSNN`` checkpoint produced by ``train.py``."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = LIFGestureSNN(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        num_classes=cfg["num_classes"],
        beta=cfg["beta"],
        threshold=cfg["threshold"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
