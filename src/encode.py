"""Spike encoding: convert continuous sEMG windows into binary spike trains {0, 1}.

Supports two classic neuromorphic encoding schemes:
  - **Rate Encoding:** Stronger muscle activity -> more spikes packed together.
  - **Delta / Threshold Encoding:** Emits a spike only when activity jumps past a threshold
    (much sparser -> lower total spike count and lower compute).
"""

from __future__ import annotations

import numpy as np


def _bin_envelope(windows: np.ndarray, num_steps: int) -> np.ndarray:
    """Rectify and downsample each window into ``num_steps`` RMS energy bins.

    Args:
        windows: Array of shape (num_windows, win_len, num_channels).
        num_steps: Number of SNN simulation time steps.

    Returns:
        Array of shape (num_windows, num_steps, num_channels).
    """
    n_win, win_len, n_ch = windows.shape
    if num_steps > win_len:
        # Upsample cleanly if window is shorter than desired step count.
        idx = np.linspace(0, win_len - 1, num_steps).astype(int)
        return np.abs(windows[:, idx, :]).astype(np.float32)

    edges = np.linspace(0, win_len, num_steps + 1).astype(int)
    binned = np.empty((n_win, num_steps, n_ch), dtype=np.float32)
    for t in range(num_steps):
        chunk = windows[:, edges[t] : max(edges[t] + 1, edges[t + 1]), :]
        binned[:, t, :] = np.sqrt(np.mean(chunk ** 2, axis=1) + 1e-8)
    return binned


def rate_encode(
    windows: np.ndarray,
    num_steps: int = 25,
    scale: float = 1.0,
    deterministic: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Convert sEMG windows into binary spike trains using rate coding.

    Output shape is **time-first** for snnTorch: ``(num_steps, num_windows, num_channels)``.
    """
    env = _bin_envelope(np.asarray(windows, dtype=np.float32), num_steps=num_steps)
    # Normalize each window+channel gently to [0, 1] probability range using global robust max.
    max_val = float(np.percentile(env, 99.0)) + 1e-6 if env.size else 1.0
    probs = np.clip((env / max_val) * scale, 0.0, 1.0)

    if deterministic:
        spikes = (probs >= 0.35).astype(np.float32)
    else:
        rng = np.random.default_rng(seed)
        spikes = (rng.random(probs.shape) < probs).astype(np.float32)

    return np.transpose(spikes, (1, 0, 2))


def delta_encode(
    windows: np.ndarray,
    num_steps: int = 25,
    threshold: float = 0.15,
) -> np.ndarray:
    """Convert sEMG windows into sparse binary spikes using delta modulation.

    Emits a spike ``1`` whenever ``|env[t] - env[t-1]| > threshold``.
    Output shape is **time-first** for snnTorch: ``(num_steps, num_windows, num_channels)``.
    """
    env = _bin_envelope(np.asarray(windows, dtype=np.float32), num_steps=num_steps)
    max_val = float(np.percentile(env, 99.0)) + 1e-6 if env.size else 1.0
    norm = np.clip(env / max_val, 0.0, 1.5)

    diff = np.zeros_like(norm)
    diff[:, 1:, :] = np.abs(norm[:, 1:, :] - norm[:, :-1, :])
    diff[:, 0, :] = norm[:, 0, :]  # initial onset pulse if muscle starts flexed
    spikes = (diff > threshold).astype(np.float32)
    return np.transpose(spikes, (1, 0, 2))


def encode_spikes(
    windows: np.ndarray,
    method: str = "rate",
    num_steps: int = 25,
    delta_threshold: float = 0.15,
    rate_scale: float = 1.0,
    deterministic: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Unified helper to encode sEMG windows using ``'rate'`` or ``'delta'``."""
    method_clean = method.strip().lower()
    if method_clean == "rate":
        return rate_encode(
            windows,
            num_steps=num_steps,
            scale=rate_scale,
            deterministic=deterministic,
            seed=seed,
        )
    if method_clean == "delta":
        return delta_encode(
            windows,
            num_steps=num_steps,
            threshold=delta_threshold,
        )
    raise ValueError(f"Unknown encoding method '{method}'. Choose 'rate' or 'delta'.")
