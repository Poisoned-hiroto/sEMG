"""Load and parse NinaPro DB2 .mat files for hand-gesture classification.

NinaPro DB2 provides raw 2000 Hz, 12-channel surface EMG signals inside
MATLAB .mat files with keys:
  - ``emg``: shape (num_samples, 12)
  - ``restimulus`` (or ``stimulus``): shape (num_samples, 1) gesture IDs
  - ``rerepetition`` (or ``repetition``): shape (num_samples, 1) trial numbers
"""

from __future__ import annotations

import glob
import os
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.io as sio

NINAPRO_DB2_FS = 2000  # Hz
DEFAULT_NUM_CHANNELS = 12

# Clean 5-class mapping used across the project & Streamlit demo.
GESTURE_NAMES: List[str] = [
    "Fist",
    "Open Hand",
    "Wrist Left",
    "Wrist Right",
    "Pinch",
]

GESTURE_COMMANDS: Dict[str, str] = {
    "Fist": "GRIP",
    "Open Hand": "RELEASE",
    "Wrist Left": "ROT_LEFT",
    "Wrist Right": "ROT_RIGHT",
    "Pinch": "PINCH_HOLD",
}

GESTURE_EMOJIS: Dict[str, str] = {
    "Fist": "✊",
    "Open Hand": "✋",
    "Wrist Left": "👈",
    "Wrist Right": "👉",
    "Pinch": "🤏",
}

# Example NinaPro DB2 Exercise 2 / Exercise 1 gesture IDs (adjustable to match your downloaded exercise).
# Maps raw NinaPro stimulus ID -> compact class index (0..4).
DEFAULT_GESTURE_MAP: Dict[int, int] = {
    1: 0,  # Fist / Flexion class
    2: 1,  # Open Hand / Extension class
    3: 2,  # Wrist Left / Radial deviation or supination
    4: 3,  # Wrist Right / Ulnar deviation or pronation
    5: 4,  # Pinch
}


def load_ninapro_mat(mat_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load one NinaPro DB2 ``.mat`` file.

    Returns:
        emg: float32 array of shape (num_samples, num_channels)
        labels: int64 array of shape (num_samples,)
    """
    if not os.path.isfile(mat_path):
        raise FileNotFoundError(f"NinaPro file not found: {mat_path}")

    mat = sio.loadmat(mat_path)
    if "emg" not in mat:
        raise KeyError(f"'emg' key missing in {mat_path}. Keys: {list(mat.keys())}")

    emg = np.asarray(mat["emg"], dtype=np.float32)
    label_key = "restimulus" if "restimulus" in mat else "stimulus"
    if label_key not in mat:
        raise KeyError(
            f"Neither 'restimulus' nor 'stimulus' found in {mat_path}."
        )
    labels = np.asarray(mat[label_key], dtype=np.int64).ravel()
    return emg, labels


def _infer_subject_id(filename: str) -> str:
    """Extract subject tag like 'S1' from 'S1_E1_A1.mat'."""
    base = os.path.basename(filename)
    match = re.search(r"(S\d+)", base, flags=re.IGNORECASE)
    return match.group(1).upper() if match else os.path.splitext(base)[0]


def load_ninapro_folder(
    folder: str,
    gesture_map: Dict[int, int] | None = None,
    max_subjects: int | None = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load all NinaPro ``.mat`` files from a folder grouped by subject ID.

    Args:
        folder: Directory containing ``S*_E*_A1.mat`` files.
        gesture_map: Optional dict mapping raw NinaPro IDs to 0..K-1 class IDs.
        max_subjects: Optional cap on how many subjects to load.

    Returns:
        Dict mapping subject ID (e.g. ``'S1'``) -> ``(emg, labels)``.
    """
    files = sorted(glob.glob(os.path.join(folder, "*.mat")))
    if not files:
        raise FileNotFoundError(
            f"No .mat files found in '{folder}'. Download NinaPro DB2 files into this folder."
        )

    subjects: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for path in files:
        sid = _infer_subject_id(path)
        if max_subjects is not None and sid not in subjects and len(subjects) >= max_subjects:
            continue

        emg, labels = load_ninapro_mat(path)
        if gesture_map is not None:
            keep = np.isin(labels, list(gesture_map.keys()))
            emg = emg[keep]
            labels = np.array([gesture_map[int(v)] for v in labels[keep]], dtype=np.int64)
        else:
            # Drop rest class (0) by default if no custom map supplied.
            keep = labels > 0
            emg = emg[keep]
            labels = labels[keep]

        if sid in subjects:
            prev_emg, prev_lbl = subjects[sid]
            subjects[sid] = (
                np.concatenate([prev_emg, emg], axis=0),
                np.concatenate([prev_lbl, labels], axis=0),
            )
        else:
            subjects[sid] = (emg, labels)

    return subjects


def remap_labels(
    labels: np.ndarray,
    selected_ids: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Filter a label array to ``selected_ids`` and remap them to 0..len-1."""
    lookup = {int(raw): idx for idx, raw in enumerate(selected_ids)}
    mask = np.isin(labels, list(lookup.keys()))
    remapped = np.array([lookup[int(v)] for v in labels[mask]], dtype=np.int64)
    return mask, remapped


def save_demo_samples(
    path: str,
    windows: np.ndarray,
    labels: np.ndarray,
    subject_ids: np.ndarray | None = None,
    fs: int = NINAPRO_DB2_FS,
) -> None:
    """Save a small subset of windows for offline testing in Streamlit Tab 2."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload: Dict[str, np.ndarray] = {
        "windows": np.asarray(windows, dtype=np.float32),
        "labels": np.asarray(labels, dtype=np.int64),
        "fs": np.asarray([fs], dtype=np.int32),
        "gesture_names": np.asarray(GESTURE_NAMES),
    }
    if subject_ids is not None:
        payload["subject_ids"] = np.asarray(subject_ids)
    np.savez_compressed(path, **payload)


def load_demo_samples(path: str) -> Dict[str, np.ndarray]:
    """Load offline demo windows saved by ``save_demo_samples``."""
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}
