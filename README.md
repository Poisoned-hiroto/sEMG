# Optimization-Driven Event-Based SNN for sEMG Hand-Gesture Recognition

Final Year B.Tech CSE Project — recognizing hand gestures from Surface Electromyography (sEMG) signals using a **Leaky Integrate-and-Fire (LIF) Spiking Neural Network (SNN)** tuned with **Optuna (Bayesian Optimization)** or **Particle Swarm Optimization (PSO)**.

## Pipeline

```text
Raw sEMG (NinaPro DB2 / Simulation)
  -> 20-450 Hz 4th-order Butterworth Bandpass + 50 Hz Notch Filter
  -> 200 ms Sliding Windows (50 ms Stride)
  -> Binary Spike Encoding (Rate or Delta/Threshold)
  -> LIF Spiking Neural Network (PyTorch + snnTorch, surrogate gradient)
  -> Gesture Prediction + Command Issued (with Optuna/PSO parameter tuning)
```

## Gestures (5 Classes)

| ID | Gesture | Prosthetic Command |
|---|---|---|
| 0 | Fist | `GRIP` |
| 1 | Open Hand | `RELEASE` |
| 2 | Wrist Left | `ROT_LEFT` |
| 3 | Wrist Right | `ROT_RIGHT` |
| 4 | Pinch | `PINCH_HOLD` |

## Project Structure

```text
sEMG/
├── data/
│   ├── raw/                  # Place NinaPro DB2 .mat files here (gitignored)
│   └── demo_samples.npz      # Generated offline sample for Streamlit Tab 2
├── src/
│   ├── ninapro_loader.py     # Loads NinaPro DB2 .mat files (2000 Hz, 12 ch)
│   ├── preprocess.py         # Bandpass, notch filter, windowing & normalization
│   ├── encode.py             # Rate & Delta binary spike encoding
│   ├── snn_model.py          # LIF SNN model (PyTorch + snnTorch)
│   ├── train.py              # Training loop & checkpoint helpers
│   ├── optimize.py           # Optuna (Bayesian) & PSO hyperparameter tuning
│   ├── evaluate.py           # Metrics, confusion matrix, latency & LOSO CV
│   └── simulate.py           # Multi-channel synthetic sEMG generator (Tab 1)
├── notebooks/
│   └── colab_train.ipynb     # Run heavy training, tuning & LOSO on free Colab GPU
├── models/
│   ├── baseline.pt           # Saved weights BEFORE optimization
│   ├── best_model.pt         # Saved weights AFTER optimization
│   └── metrics.json          # Comparison + confusion matrix + LOSO results
├── app.py                    # 4-tab Streamlit live demo
└── requirements.txt
```

## Quick Start

### 1. Train Once (Google Colab — Free GPU)
1. Open `notebooks/colab_train.ipynb` in Google Colab and switch Runtime to **GPU**.
2. Set `USE_SYNTHETIC = True` for a quick 2-minute end-to-end test, **or** upload NinaPro DB2 `S*_E1_A1.mat` files to `data/raw/` and set `USE_SYNTHETIC = False`.
3. Click **Run All**.
4. Download `baseline.pt`, `best_model.pt`, `metrics.json` into `models/` and `demo_samples.npz` into `data/`.

### 2. Run the Live Demo (Your Laptop — Works Offline!)
```bash
git clone https://github.com/Poisoned-hiroto/sEMG.git
cd sEMG
pip install -r requirements.txt
streamlit run app.py
```
Open `http://localhost:8501` — you will get 4 tabs:
1. **Live Simulation** — Pick a gesture, toggle Rate/Delta, adjust the noise slider, watch real filters + spikes + predictions.
2. **Real NinaPro Test** — Test on unseen-subject samples (`demo_samples.npz` or upload `.mat`/`.npz`/`.csv`).
3. **Before vs After Tuning** — Compare default vs Optuna/PSO SNN (Accuracy, Macro-F1, Spike Count, Latency).
4. **Evaluation & LOSO** — Confusion matrix, per-gesture metrics, and Leave-One-Subject-Out generalization chart.

## NinaPro DB2 Notes

- Download **NinaPro DB2** (raw **2000 Hz**, **12 channels**) — DB1 is 100 Hz and too slow for a 20–450 Hz bandpass filter.
- Start with just **3–5 subjects** (e.g., `S1_E1_A1.mat` to `S5_E1_A1.mat`) inside `data/raw/`.
- Each `.mat` file contains `emg` (`(samples, 12)`) and `restimulus` (`(samples,)` gesture IDs).
