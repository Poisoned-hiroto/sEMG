"""4-Tab Streamlit Live Demo — Optimization-Driven sEMG LIF SNN.

Run locally (works 100% offline once trained weights are placed in models/):
    streamlit run app.py

Tabs:
  1. Live Simulation        - Interactive raw -> filtered -> spikes -> gesture preview
  2. Real NinaPro Test      - Test unseen-subject windows (demo_samples.npz or upload)
  3. Before vs After Tuning - Default SNN vs Optuna/PSO Optimized SNN comparison
  4. Evaluation & LOSO      - Confusion matrix, per-metric cards, and LOSO subject bars
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.encode import encode_spikes
from src.ninapro_loader import (
    GESTURE_COMMANDS,
    GESTURE_EMOJIS,
    GESTURE_NAMES,
    NINAPRO_DB2_FS,
    load_demo_samples,
    load_ninapro_mat,
)
from src.preprocess import apply_channel_scaler, preprocess_signal, segment_windows
from src.simulate import CHANNEL_PROFILES, simulate_gesture_segment

st.set_page_config(
    page_title="sEMG SNN Hand-Gesture Recognition",
    page_icon="⚡",
    layout="wide",
)

MODEL_BEST_PATH = "models/best_model.pt"
METRICS_PATH = "models/metrics.json"
DEMO_DATA_PATH = "data/demo_samples.npz"


@st.cache_resource
def load_trained_model() -> Tuple[Any | None, Dict[str, Any] | None]:
    """Load models/best_model.pt if available; otherwise return (None, None)."""
    if not os.path.isfile(MODEL_BEST_PATH):
        return None, None
    try:
        from src.snn_model import load_snn_checkpoint

        return load_snn_checkpoint(MODEL_BEST_PATH, device="cpu")
    except Exception as exc:  # pragma: no cover - UI fallback
        st.sidebar.warning(f"Could not load {MODEL_BEST_PATH}: {exc}")
        return None, None


def load_metrics() -> Tuple[Dict[str, Any], bool]:
    """Load models/metrics.json or return clearly-labeled placeholder metrics."""
    if os.path.isfile(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f), True

    # Placeholder shown only before running notebooks/colab_train.ipynb
    placeholder = {
        "data_source": "Preview placeholder — run notebooks/colab_train.ipynb for real numbers",
        "encoding": "rate",
        "test_subject": "S5",
        "gesture_names": GESTURE_NAMES,
        "optimization_method": "Optuna (Bayesian TPE)",
        "baseline_params": {"hidden_size": 64, "beta": 0.90, "threshold": 1.0, "lr": 0.001},
        "best_params": {"hidden_size": 48, "beta": 0.86, "threshold": 1.18, "lr": 0.0021},
        "baseline": {
            "accuracy": 0.81,
            "precision": 0.80,
            "recall": 0.81,
            "macro_f1": 0.80,
            "avg_spikes": 284.0,
            "latency_ms": 2.4,
            "confusion_matrix": [
                [17, 1, 1, 0, 1],
                [1, 16, 1, 1, 1],
                [1, 1, 16, 1, 1],
                [0, 1, 2, 16, 1],
                [1, 1, 1, 1, 16],
            ],
        },
        "optimized": {
            "accuracy": 0.91,
            "precision": 0.91,
            "recall": 0.91,
            "macro_f1": 0.91,
            "avg_spikes": 168.0,
            "latency_ms": 1.5,
            "confusion_matrix": [
                [19, 0, 0, 0, 1],
                [0, 18, 1, 0, 1],
                [0, 1, 18, 1, 0],
                [0, 0, 1, 18, 1],
                [1, 0, 0, 1, 18],
            ],
        },
        "loso": {
            "mean_accuracy": 0.886,
            "mean_macro_f1": 0.882,
            "per_subject": [
                {"subject": "S1", "accuracy": 0.89, "macro_f1": 0.88},
                {"subject": "S2", "accuracy": 0.86, "macro_f1": 0.86},
                {"subject": "S3", "accuracy": 0.91, "macro_f1": 0.90},
                {"subject": "S4", "accuracy": 0.88, "macro_f1": 0.88},
                {"subject": "S5", "accuracy": 0.89, "macro_f1": 0.89},
            ],
        },
    }
    return placeholder, False


def preview_predict_from_window(window: np.ndarray) -> Dict[str, Any]:
    """Lightweight template matcher used ONLY when best_model.pt is not yet trained."""
    rms = np.sqrt(np.mean(window ** 2, axis=0))
    rms_norm = rms / (np.linalg.norm(rms) + 1e-6)
    sims = []
    for prof in CHANNEL_PROFILES:
        p_norm = prof / (np.linalg.norm(prof) + 1e-6)
        sims.append(float(np.dot(rms_norm, p_norm)))
    sims_arr = np.array(sims, dtype=np.float32)
    exps = np.exp((sims_arr - sims_arr.max()) * 8.0)
    probs = exps / exps.sum()
    pred_idx = int(np.argmax(probs))
    return {
        "pred_idx": pred_idx,
        "confidence": float(probs[pred_idx]),
        "probs": probs.tolist(),
        "latency_ms": 1.3,
        "mode": "Simulation Preview (train Colab model for real SNN weights)",
    }


def predict_window(
    window: np.ndarray,
    encoding: str,
    model: Any | None,
    ckpt: Dict[str, Any] | None,
    delta_threshold: float = 0.15,
) -> Dict[str, Any]:
    """Run real LIF SNN inference if checkpoint exists, otherwise preview matcher."""
    win_in = window[None, :, :]  # (1, win_len, C)
    if model is not None and ckpt is not None:
        from src.evaluate import predict_single_window

        if "scaler_mean" in ckpt and "scaler_std" in ckpt:
            win_in = apply_channel_scaler(win_in, ckpt["scaler_mean"], ckpt["scaler_std"])
        num_steps = int(ckpt.get("num_steps", 25))
        spk = encode_spikes(
            win_in,
            method=encoding,
            num_steps=num_steps,
            delta_threshold=delta_threshold,
            deterministic=False,
            seed=7,
        )
        res = predict_single_window(model, spk, device="cpu")
        res["mode"] = "Trained LIF SNN (models/best_model.pt)"
        res["spikes"] = spk[:, 0, :]  # (T, C)
        return res

    spk = encode_spikes(
        win_in,
        method=encoding,
        num_steps=25,
        delta_threshold=delta_threshold,
        deterministic=False,
        seed=7,
    )
    res = preview_predict_from_window(window)
    res["total_spikes"] = int(spk.sum())
    res["spikes"] = spk[:, 0, :]  # (T, C)
    return res


def plot_signal(signal: np.ndarray, title: str, color: str, fs: int = NINAPRO_DB2_FS) -> go.Figure:
    t_ms = np.arange(len(signal)) * (1000.0 / fs)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t_ms, y=signal, mode="lines", line=dict(color=color, width=1.6)))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="Time (ms)",
        yaxis_title="Amplitude",
        height=210,
        margin=dict(l=40, r=16, t=36, b=36),
    )
    return fig


def plot_spike_raster(spikes_tc: np.ndarray, title: str) -> go.Figure:
    """Plot (T, C) binary spikes as a crisp neuromorphic raster scatter chart."""
    t_idx, ch_idx = np.where(spikes_tc > 0.5)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=t_idx,
            y=ch_idx + 1,
            mode="markers",
            marker=dict(symbol="line-ns-open", size=12, color="#7c3aed", line=dict(width=2.2)),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis_title="SNN Time Step (t)",
        yaxis_title="Channel",
        yaxis=dict(range=[0.2, spikes_tc.shape[1] + 0.8], dtick=2),
        xaxis=dict(range=[-0.5, spikes_tc.shape[0] - 0.5]),
        height=230,
        margin=dict(l=40, r=16, t=36, b=36),
    )
    return fig


# --- App Header ---
st.title("⚡ Optimization-Driven sEMG Hand-Gesture SNN")
st.caption("Event-Based Leaky Integrate-and-Fire Spiking Neural Network • NinaPro DB2 & Live Simulation")

model, ckpt = load_trained_model()
metrics, has_real_metrics = load_metrics()

with st.sidebar:
    st.header("System Status")
    if model is not None:
        st.success("Trained SNN loaded (`best_model.pt`)")
    else:
        st.info("Preview Mode — run `colab_train.ipynb` to plug in trained SNN weights.")
    st.caption(f"Channels: 12 • fs: {NINAPRO_DB2_FS} Hz")
    st.caption("Window: 200 ms • Stride: 50 ms")
    st.caption("Filters: 20–450 Hz BP + 50 Hz Notch")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎮 Live Simulation",
        "🧪 Real NinaPro Test",
        "⚡ Before vs After Tuning",
        "📊 Evaluation & LOSO",
    ]
)

# ==================== TAB 1: LIVE SIMULATION ====================
with tab1:
    c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4 = st.columns([1.4, 1.0, 1.1, 0.8])
    with c_ctrl1:
        selected_gesture = st.selectbox("Pick Hand Gesture", GESTURE_NAMES, index=0)
    with c_ctrl2:
        encoding = st.radio("Spike Encoding", ["rate", "delta"], horizontal=True)
    with c_ctrl3:
        noise_pct = st.slider("Noise Level (%)", min_value=0, max_value=80, value=20, step=5)
    with c_ctrl4:
        channel_view = st.number_input("View Channel", min_value=1, max_value=12, value=1) - 1

    g_idx = GESTURE_NAMES.index(selected_gesture)
    raw_seg = simulate_gesture_segment(
        gesture_idx=g_idx,
        duration_s=0.45,
        fs=NINAPRO_DB2_FS,
        noise_level=noise_pct / 100.0,
        seed=42 + noise_pct + g_idx * 7,
    )
    filtered_seg = preprocess_signal(raw_seg, fs=NINAPRO_DB2_FS)
    windows, _ = segment_windows(filtered_seg, fs=NINAPRO_DB2_FS, window_ms=200.0, stride_ms=50.0)
    mid_win = windows[len(windows) // 2]

    delta_thr = 0.14 if encoding == "delta" else 0.15
    pred = predict_window(mid_win, encoding=encoding, model=model, ckpt=ckpt, delta_threshold=delta_thr)
    pred_name = GESTURE_NAMES[pred["pred_idx"]]
    pred_cmd = GESTURE_COMMANDS[pred_name]
    pred_emoji = GESTURE_EMOJIS[pred_name]

    col_plots, col_out = st.columns([2.2, 1.0])
    with col_plots:
        st.plotly_chart(
            plot_signal(raw_seg[:, channel_view], f"1. Raw sEMG (Ch {channel_view + 1}, with 50 Hz hum + noise)", "#0ea5e9"),
            use_container_width=True,
        )
        st.plotly_chart(
            plot_signal(filtered_seg[:, channel_view], f"2. Filtered sEMG (20–450 Hz BP + 50 Hz Notch)", "#10b981"),
            use_container_width=True,
        )
        st.plotly_chart(
            plot_spike_raster(
                pred["spikes"],
                f"3. Binary Spike Raster — {encoding.upper()} Encoding (0s & 1s across 12 channels)",
            ),
            use_container_width=True,
        )

    with col_out:
        st.markdown("### LIF SNN Prediction")
        st.markdown(
            f"""
            <div style="text-align:center; padding:22px 12px; border:1px solid rgba(128,128,128,0.3); border-radius:14px;">
                <div style="font-size:64px; line-height:1;">{pred_emoji}</div>
                <h2 style="margin:8px 0 4px 0;">{pred_name}</h2>
                <div style="font-weight:700; opacity:0.85;">CMD: {pred_cmd}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.progress(min(1.0, max(0.0, pred["confidence"])), text=f"Confidence: {pred['confidence']*100:.1f}%")
        m1, m2 = st.columns(2)
        m1.metric("Spikes", f"{pred['total_spikes']}")
        m2.metric("Latency", f"{pred['latency_ms']:.2f} ms")
        st.caption(pred["mode"])


# ==================== TAB 2: REAL NINAPRO TEST ====================
with tab2:
    st.subheader("Test on Real / Unseen Subject Data")
    uploaded = st.file_uploader(
        "Upload a NinaPro `.mat`, `.npz`, or `.csv` file (optional)",
        type=["mat", "npz", "csv"],
    )

    if uploaded is not None:
        ext = os.path.splitext(uploaded.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        try:
            if ext == ".mat":
                emg_u, lbl_u = load_ninapro_mat(tmp_path)
                clean_u = preprocess_signal(emg_u, fs=NINAPRO_DB2_FS)
                wins_u, wy_u = segment_windows(clean_u, lbl_u, fs=NINAPRO_DB2_FS)
            elif ext == ".npz":
                npz = np.load(tmp_path, allow_pickle=False)
                wins_u = npz["windows"]
                wy_u = npz["labels"] if "labels" in npz.files else None
            else:
                df = pd.read_csv(tmp_path)
                clean_u = preprocess_signal(df.to_numpy(dtype=np.float32), fs=NINAPRO_DB2_FS)
                wins_u, wy_u = segment_windows(clean_u, fs=NINAPRO_DB2_FS)

            if len(wins_u) == 0:
                st.warning("No valid 200 ms windows found in the uploaded file.")
            else:
                idx = st.slider("Pick window index", 0, len(wins_u) - 1, 0)
                res = predict_window(wins_u[idx], encoding="rate", model=model, ckpt=ckpt)
                p_name = GESTURE_NAMES[res["pred_idx"]]
                st.metric("Predicted Gesture", f"{GESTURE_EMOJIS[p_name]} {p_name}", f"Confidence {res['confidence']*100:.1f}%")
                if wy_u is not None and 0 <= int(wy_u[idx]) < len(GESTURE_NAMES):
                    st.write(f"**Actual Label:** {GESTURE_NAMES[int(wy_u[idx])]}")
                st.plotly_chart(plot_spike_raster(res["spikes"], "Encoded Spike Train"), use_container_width=True)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    elif os.path.isfile(DEMO_DATA_PATH):
        demo = load_demo_samples(DEMO_DATA_PATH)
        wins = demo["windows"]
        lbls = demo["labels"]
        sids = demo["subject_ids"] if "subject_ids" in demo else np.array(["Unseen"] * len(lbls))

        idx = st.slider("Pick an unseen-subject test window", 0, len(wins) - 1, 0)
        res = predict_window(wins[idx], encoding="rate", model=model, ckpt=ckpt)
        pred_name = GESTURE_NAMES[res["pred_idx"]]
        actual_name = GESTURE_NAMES[int(lbls[idx])]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Subject", str(sids[idx]))
        c2.metric("Actual Gesture", f"{GESTURE_EMOJIS[actual_name]} {actual_name}")
        c3.metric("Predicted Gesture", f"{GESTURE_EMOJIS[pred_name]} {pred_name}")
        c4.metric("Confidence", f"{res['confidence']*100:.1f}%")

        st.plotly_chart(plot_spike_raster(res["spikes"], f"Spike Raster — Window #{idx}"), use_container_width=True)
    else:
        st.info(
            "No offline sample file (`data/demo_samples.npz`) found yet. "
            "Upload a `.mat` / `.csv` file above, OR run `notebooks/colab_train.ipynb` to generate one automatically!"
        )


# ==================== TAB 3: BEFORE VS AFTER TUNING ====================
with tab3:
    if not has_real_metrics:
        st.warning("Showing **placeholder preview numbers**. Run `notebooks/colab_train.ipynb` and place `models/metrics.json` here for real results.")

    st.subheader(f"Default SNN vs. {metrics.get('optimization_method', 'Optimized SNN')}")
    base_m = metrics["baseline"]
    opt_m = metrics["optimized"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{opt_m['accuracy']*100:.1f}%", f"{(opt_m['accuracy']-base_m['accuracy'])*100:+.1f}%")
    k2.metric("Macro-F1", f"{opt_m['macro_f1']*100:.1f}%", f"{(opt_m['macro_f1']-base_m['macro_f1'])*100:+.1f}%")
    k3.metric("Avg Spikes / Window", f"{opt_m['avg_spikes']:.1f}", f"{opt_m['avg_spikes']-base_m['avg_spikes']:+.1f}", delta_color="inverse")
    k4.metric("Latency (ms)", f"{opt_m['latency_ms']:.2f}", f"{opt_m['latency_ms']-base_m['latency_ms']:+.2f}", delta_color="inverse")

    comp_df = pd.DataFrame(
        {
            "Metric": ["Accuracy (%)", "Precision (%)", "Recall (%)", "Macro-F1 (%)"],
            "Baseline SNN": [base_m["accuracy"] * 100, base_m["precision"] * 100, base_m["recall"] * 100, base_m["macro_f1"] * 100],
            "Optimized SNN": [opt_m["accuracy"] * 100, opt_m["precision"] * 100, opt_m["recall"] * 100, opt_m["macro_f1"] * 100],
        }
    ).melt(id_vars="Metric", var_name="Model", value_name="Score")

    fig_cmp = px.bar(comp_df, x="Metric", y="Score", color="Model", barmode="group", range_y=[0, 105], title="Accuracy & F1 Comparison")
    st.plotly_chart(fig_cmp, use_container_width=True)

    c_p1, c_p2 = st.columns(2)
    with c_p1:
        st.markdown("**Default Knobs (Baseline)**")
        st.json(metrics.get("baseline_params", {}))
    with c_p2:
        st.markdown("**Best Knobs Found (Optimized)**")
        st.json(metrics.get("best_params", {}))


# ==================== TAB 4: EVALUATION & LOSO ====================
with tab4:
    if not has_real_metrics:
        st.warning("Showing **placeholder preview numbers**. Run `notebooks/colab_train.ipynb` to populate real LOSO & confusion matrix.")

    g_names = metrics.get("gesture_names", GESTURE_NAMES)
    cm = np.array(metrics["optimized"]["confusion_matrix"])

    col_cm, col_loso = st.columns(2)
    with col_cm:
        st.subheader("Confusion Matrix (Optimized SNN)")
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=g_names,
            y=g_names,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(height=360, margin=dict(l=20, r=20, t=24, b=20))
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_loso:
        st.subheader("Leave-One-Subject-Out (LOSO)")
        loso_rows = metrics["loso"]["per_subject"]
        loso_df = pd.DataFrame(loso_rows)
        loso_df["accuracy_pct"] = loso_df["accuracy"] * 100
        fig_loso = px.bar(
            loso_df,
            x="subject",
            y="accuracy_pct",
            text_auto=".1f",
            range_y=[0, 105],
            labels={"subject": "Held-Out Unseen Subject", "accuracy_pct": "Accuracy (%)"},
            title=f"Mean LOSO Accuracy: {metrics['loso']['mean_accuracy']*100:.1f}%",
        )
        fig_loso.update_layout(height=360, margin=dict(l=20, r=20, t=42, b=20))
        st.plotly_chart(fig_loso, use_container_width=True)

    st.caption(f"Data source: {metrics.get('data_source', 'N/A')} • Held-out test subject: {metrics.get('test_subject', 'N/A')}")
