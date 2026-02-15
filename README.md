# Ground Contact Time (GCT) Estimation Using Smartphone Accelerometer Data

## Dataset & Data Collection

### Device
Samsung Galaxy S24 (SM-S721B) smartphone, using the built-in accelerometer.

### Data Collection App
A custom Android app ("Gait Logger") was developed in Kotlin specifically for this project. It records raw accelerometer data at ~125 Hz and exports timestamped CSV files with columns: `timestamp_ms, ax, ay, az` (in m/s²).

### Collection Protocol
- **Subjects**: 3 individuals
- **Trials**: 10 walking trials per subject (60 seconds each)
- **Total recordings**: 30 raw CSV files (29 used after quality filtering; 1 excluded due to timing anomaly)
- **Phone placement**: Held in hand at natural position during walking
- **Environment**: Indoor flat surface, steady-state walking

### Dataset Statistics
- **Total valid steps detected**: 2,118
- **Total windows extracted**: 1,539 (1,231 train / 308 test)
- **Window size**: 250 samples (2 seconds at 125 Hz)
- **Window overlap**: 50% (stride of 125 samples)
- **Channels per window**: 4 (ax, ay, az, magnitude)

---

## Approach & Methodology

### Step 1: Signal Preprocessing
Raw accelerometer signals undergo the following processing chain:
1. **Detrending** — Remove per-channel DC offset (gravity component)
2. **Bandpass Filtering** — 4th-order Butterworth filter (0.5–20 Hz) in Second-Order Sections (SOS) form to isolate gait-frequency components and remove high-frequency sensor noise
3. **Magnitude Computation** — √(ax² + ay² + az²) provides an orientation-invariant 4th channel
4. **Z-score Normalization** — Per-channel normalization using training set statistics
5. **Clipping** — Values beyond ±5σ are clamped to prevent outlier effects

### Step 2: Step Detection & Gait Event Identification
1. **Step peaks** detected on the magnitude signal using `scipy.signal.find_peaks` with tuned prominence and minimum distance constraints
2. **Heel Strike (HS)** — Identified as the deepest valley in the first half of each gait cycle
3. **Toe Off (TO)** — Identified as the deepest valley in the second half of each gait cycle
4. **GCT Computation** — `GCT = TO_time - HS_time`, filtered to the physiological range of 200–600 ms

### Step 3: Windowing & Labeling
- Each 250-sample window is labeled with the **mean GCT** of all complete gait cycles within that window
- 50% overlap provides higher temporal resolution (one prediction per second)

### Step 4: Model Training
Two categories of models were trained and compared:

**Classical ML (on 63 hand-crafted features per window):**
- Linear Regression, Ridge Regression, Random Forest, XGBoost (GBR)
- Features include: time-domain statistics (mean, std, RMS, skew, kurtosis, ZCR), frequency-domain features (dominant frequency, spectral centroid, band power), and gait-specific features (energy, entropy)

**Deep Learning (on raw normalized windows):**
- **1D CNN**: 3 convolutional blocks (Conv1D → ReLU → MaxPool) followed by global average pooling and 2 fully connected layers. 45,156 trainable parameters.
- **CNN+LSTM**: Same CNN backbone with an LSTM layer before the FC head

**Training configuration**: Adam optimizer, learning rate 0.001, cosine annealing scheduler, batch size 32, 200 epochs with early stopping (patience 30).

**Evaluation split**: 80/20 random split at window level.

### Step 5: Android Deployment
The best-performing model (1D CNN) was deployed on Android using a **custom pure-Kotlin inference engine** — no TensorFlow Lite or ONNX Runtime dependency. BatchNorm layers were algebraically fused into the Conv weights before export, reducing the model to simple matrix operations.

The real-time pipeline includes:
- **Activity gating** — Inference runs only when walking is detected (magnitude variance + step count thresholds)
- **Calibration phase** — 3 seconds of standing-still data to establish a sensor noise baseline
- **Smoothing** — 5-window moving average on raw CNN predictions for stable display
- **Latency measurement** — End-to-end inference time displayed on the dashboard (typically < 1 ms)

---

## Results & Observations

### Model Performance (80/20 Random Split, Test Set)

| Model              | MAE (ms) | RMSE (ms) | R²    |
|--------------------|----------|-----------|-------|
| Linear Regression  | 29.6     | 40.7      | 0.237 |
| Ridge Regression   | 29.3     | 40.4      | 0.246 |
| Random Forest      | 27.3     | 40.5      | 0.243 |
| XGBoost (GBR)      | 27.6     | 40.9      | 0.227 |
| **1D CNN**         | **27.0** | **38.0**  | **0.335** |
| CNN+LSTM           | 28.1     | 42.0      | 0.187 |

### Observations

1. **CNN outperforms classical ML**: The 1D CNN achieved the lowest RMSE (38.0 ms) and highest R² (0.335), demonstrating that learning directly from raw signal windows captures temporal patterns that hand-crafted features miss.

2. **CNN+LSTM underperformed**: Adding an LSTM layer did not help. The 2-second windows are likely too short for LSTM's sequential memory to provide additional benefit over the CNN's local receptive field.

3. **Modest R² is expected**: An R² of 0.335 reflects the inherent challenge: (a) only 3 subjects limits inter-subject variability coverage, (b) GCT labels are heuristic approximations, and (c) phone placement in hand introduces motion artifacts not present in body-mounted sensor studies.

4. **Real-time feasibility confirmed**: The pure-Kotlin CNN inference runs in < 1 ms per window on a mid-range smartphone, proving that on-device GCT estimation is computationally viable without dedicated ML hardware or libraries.

5. **Activity gating is essential**: Without the gating mechanism, the CNN produces nonsensical predictions during standing, sitting, or phone handling. The dual-criterion gate (variance + step count) effectively eliminates false predictions.

---

## Visualization

Event detection plots for all 29 recordings are available in `output_v3/plots/`. Each plot shows the raw and filtered accelerometer signal with detected step peaks, heel strikes, and toe-off events overlaid. Training diagnostic plots (learning curves, prediction scatter, results summary) are also included.

---

## Project Structure

```
GCT Estimation/
├── android-app/                    # Gait Logger Android app (Kotlin)
│   └── app/src/main/
│       ├── assets/
│       │   ├── gct_config.json     # Signal processing config
│       │   └── model_weights.json  # CNN weights (~188KB)
│       └── java/.../gct/           # GCT estimation module (6 files)
├── recording_outputs/
│   ├── raw_V1/                     # 29 raw accelerometer CSVs
│   └── gait_metadata_V2.csv       # Recording metadata
├── output_v3/
│   ├── artifacts/                  # Preprocessed data & features
│   ├── models/                     # Saved model checkpoints
│   ├── plots/                      # 32 visualization plots
│   └── deploy/                     # Deployment config & weights
├── config.json                     # Python pipeline configuration
├── preprocess.py                   # Data ingestion → windowed datasets
├── train.py                        # ML/DL model training & evaluation
├── export_weights.py               # PyTorch → JSON weight export
├── validate_android.py             # Cross-platform numerical validation
├── SHORT_NOTE.txt                  # Limitations & future improvements
├── DEPLOYMENT.md                   # Android integration guide
└── README.md                       # This file
```
