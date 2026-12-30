"""Signal preprocessing for raw surface EMG (sEMG).

Matches the project specification:
  1. 20-450 Hz 4th-order Butterworth bandpass filter
  2. 50 Hz notch filter (removes powerline interference)
  3. Sliding windows: 200 ms window length, 50 ms stride
  4. Per-channel standardization (fit on training data only to avoid leakage)
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt


def bandpass_filter(
    emg: np.ndarray,
    fs: int = 2000,
    lowcut: float = 20.0,
    highcut: float = 450.0,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter along axis 0.

    Uses second-order sections (``sosfiltfilt``) for numerical stability.
    """
    emg = np.asarray(emg, dtype=np.float32)
    nyq = 0.5 * fs
    high = min(highcut, nyq * 0.95)
    low = max(lowcut, 1.0)
    if low >= high:
        raise ValueError(
            f"Invalid bandpass range ({low}, {high}) Hz for sampling rate fs={fs} Hz. "
            "Use raw NinaPro DB2 (2000 Hz) for 20-450 Hz filtering."
        )
    sos = butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")
    # Ensure signal is long enough for filtfilt padding.
    padlen = min(3 * (2 * len(sos) + 1), max(0, emg.shape[0] - 1))
    if emg.shape[0] <= padlen + 1:
        return emg.copy()
    return sosfiltfilt(sos, emg, axis=0).astype(np.float32)


def notch_filter(
    emg: np.ndarray,
    fs: int = 2000,
    freq: float = 50.0,
    quality: float = 30.0,
) -> np.ndarray:
    """Remove 50 Hz (or 60 Hz) mains powerline hum using a zero-phase notch filter."""
    emg = np.asarray(emg, dtype=np.float32)
    nyq = 0.5 * fs
    if freq >= nyq * 0.95:
        return emg.copy()
    b, a = iirnotch(freq / nyq, quality)
    padlen = min(3 * max(len(a), len(b)), max(0, emg.shape[0] - 1))
    if emg.shape[0] <= padlen + 1:
        return emg.copy()
    return filtfilt(b, a, emg, axis=0).astype(np.float32)


def preprocess_signal(
    emg: np.ndarray,
    fs: int = 2000,
    lowcut: float = 20.0,
    highcut: float = 450.0,
    notch_freq: float = 50.0,
    order: int = 4,
) -> np.ndarray:
    """Clean raw sEMG with bandpass + 50 Hz notch filtering."""
    filtered = bandpass_filter(emg, fs=fs, lowcut=lowcut, highcut=highcut, order=order)
    filtered = notch_filter(filtered, fs=fs, freq=notch_freq)
    return filtered


def segment_windows(
    emg: np.ndarray,
    labels: np.ndarray | None = None,
    fs: int = 2000,
    window_ms: float = 200.0,
    stride_ms: float = 50.0,
    min_purity: float = 0.7,
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Slice continuous sEMG into overlapping time windows.

    Args:
        emg: Array of shape (num_samples, num_channels).
        labels: Optional 1D label array of shape (num_samples,).
        fs: Sampling rate in Hz.
        window_ms: Window length in milliseconds (default 200 ms -> 400 samples @ 2 kHz).
        stride_ms: Step size in milliseconds (default 50 ms -> 100 samples @ 2 kHz).
        min_purity: If labels are provided, keep only windows where the majority label
            covers at least this fraction of the window.

    Returns:
        windows: float32 array of shape (num_windows, window_samples, num_channels)
        window_labels: int64 array of shape (num_windows,) or None
    """
    emg = np.asarray(emg, dtype=np.float32)
    win_len = max(1, int(round(fs * window_ms / 1000.0)))
    stride = max(1, int(round(fs * stride_ms / 1000.0)))

    windows = []
    win_labels = []

    for start in range(0, emg.shape[0] - win_len + 1, stride):
        end = start + win_len
        if labels is not None:
            seg_lbl = labels[start:end]
            vals, counts = np.unique(seg_lbl, return_counts=True)
            best_idx = int(np.argmax(counts))
            if counts[best_idx] / win_len < min_purity:
                continue
            win_labels.append(int(vals[best_idx]))
        windows.append(emg[start:end])

    if not windows:
        empty = np.empty((0, win_len, emg.shape[1]), dtype=np.float32)
        return empty, (np.empty((0,), dtype=np.int64) if labels is not None else None)

    out_x = np.stack(windows, axis=0).astype(np.float32)
    out_y = np.asarray(win_labels, dtype=np.int64) if labels is not None else None
    return out_x, out_y


def fit_channel_scaler(windows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std across training windows."""
    mean = windows.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = (windows.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
    return mean, std


def apply_channel_scaler(
    windows: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Standardize windows using precomputed training mean and std."""
    return ((windows - mean) / (std + 1e-6)).astype(np.float32)
