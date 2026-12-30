"""Realistic synthetic 12-channel sEMG simulator for live demos & fast testing.

Generates distinct forearm muscle activation profiles for the 5 project gestures
so you can test the entire pipeline (filters -> spikes -> LIF SNN -> Optuna -> LOSO)
even before downloading NinaPro DB2 files.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from src.ninapro_loader import GESTURE_NAMES

# Each row defines relative activation strength across 12 virtual forearm EMG channels.
CHANNEL_PROFILES = np.array(
    [
        # Fist: strong flexor channels (0-5)
        [1.00, 0.95, 0.88, 0.78, 0.72, 0.65, 0.22, 0.18, 0.25, 0.20, 0.30, 0.24],
        # Open Hand: strong extensor channels (6-11)
        [0.18, 0.20, 0.15, 0.22, 0.25, 0.18, 0.92, 0.98, 0.85, 0.76, 0.70, 0.66],
        # Wrist Left: radial-side burst (0,1,6,7,10)
        [0.85, 0.80, 0.22, 0.16, 0.20, 0.18, 0.88, 0.82, 0.24, 0.18, 0.74, 0.20],
        # Wrist Right: ulnar-side burst (3,4,5,8,9,11)
        [0.18, 0.20, 0.28, 0.82, 0.92, 0.85, 0.20, 0.16, 0.78, 0.88, 0.22, 0.75],
        # Pinch: focused fine-motor channels (1,2,4,7,10,11)
        [0.24, 0.90, 0.85, 0.20, 0.78, 0.22, 0.24, 0.86, 0.18, 0.20, 0.82, 0.80],
    ],
    dtype=np.float32,
)

# Dominant spectral frequencies (Hz) for each gesture to mimic distinct motor units.
GESTURE_FREQS = [85.0, 62.0, 115.0, 138.0, 165.0]


def simulate_gesture_segment(
    gesture_idx: int,
    duration_s: float = 1.0,
    fs: int = 2000,
    noise_level: float = 0.20,
    subject_gain: np.ndarray | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate a raw multi-channel sEMG recording for one gesture.

    Adds realistic muscle-burst envelopes, 50 Hz mains powerline hum, slow baseline
    drift (<10 Hz), and white sensor noise.
    """
    rng = np.random.default_rng(seed)
    n_samples = max(1, int(round(duration_s * fs)))
    t = np.arange(n_samples, dtype=np.float32) / fs
    n_ch = CHANNEL_PROFILES.shape[1]

    profile = CHANNEL_PROFILES[int(gesture_idx) % len(CHANNEL_PROFILES)].copy()
    if subject_gain is not None:
        profile = profile * subject_gain

    base_freq = GESTURE_FREQS[int(gesture_idx) % len(GESTURE_FREQS)]

    # Smooth contraction envelope (rises, holds, dips slightly)
    envelope = (0.35 + 0.65 * np.sin(np.pi * np.linspace(0.08, 0.92, n_samples))).astype(np.float32)
    envelope = np.clip(envelope, 0.0, 1.0)

    emg = np.empty((n_samples, n_ch), dtype=np.float32)
    for ch in range(n_ch):
        phase = float(rng.uniform(0, 2 * np.pi))
        f1 = base_freq + float(rng.uniform(-12, 12))
        f2 = min(400.0, f1 * 1.9 + float(rng.uniform(-15, 15)))
        carrier = 0.65 * np.sin(2 * np.pi * f1 * t + phase) + 0.35 * np.sin(2 * np.pi * f2 * t + phase * 0.7)
        muscle = carrier * envelope * profile[ch]

        # Realistic noise components: 50 Hz wall-plug hum + slow drift + Gaussian static
        hum_50hz = noise_level * 0.45 * np.sin(2 * np.pi * 50.0 * t + float(rng.uniform(0, np.pi)))
        drift = noise_level * 0.35 * np.sin(2 * np.pi * 2.5 * t + float(rng.uniform(0, np.pi)))
        static = rng.normal(0.0, noise_level * 0.45, size=n_samples).astype(np.float32)

        emg[:, ch] = muscle + hum_50hz + drift + static

    return emg


def generate_synthetic_subjects(
    num_subjects: int = 5,
    reps_per_gesture: int = 8,
    duration_s: float = 0.6,
    fs: int = 2000,
    noise_level: float = 0.22,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Create a multi-subject synthetic dataset mimicking NinaPro DB2 structure.

    Each subject gets slightly different per-channel gains so LOSO cross-validation
    tests realistic cross-user generalization.
    """
    rng = np.random.default_rng(seed)
    subjects: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for s in range(num_subjects):
        sid = f"S{s + 1}"
        # Person-to-person anatomical gain difference (+/- 25%)
        subject_gain = rng.uniform(0.75, 1.25, size=(CHANNEL_PROFILES.shape[1],)).astype(np.float32)

        emg_parts = []
        lbl_parts = []
        for g_idx in range(len(GESTURE_NAMES)):
            for _ in range(reps_per_gesture):
                seg = simulate_gesture_segment(
                    gesture_idx=g_idx,
                    duration_s=duration_s,
                    fs=fs,
                    noise_level=noise_level * float(rng.uniform(0.75, 1.35)),
                    subject_gain=subject_gain,
                    seed=int(rng.integers(0, 1_000_000)),
                )
                emg_parts.append(seg)
                lbl_parts.append(np.full(seg.shape[0], g_idx, dtype=np.int64))

        subjects[sid] = (
            np.concatenate(emg_parts, axis=0),
            np.concatenate(lbl_parts, axis=0),
        )

    return subjects
