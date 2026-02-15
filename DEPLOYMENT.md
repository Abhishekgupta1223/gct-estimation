# GCT Estimation — Android Deployment Guide

## Overview

Real-time **Ground Contact Time (GCT)** estimation on Android using a 1D CNN model.
The pipeline runs on-device during accelerometer recording at ~125 Hz, displaying
GCT predictions (in milliseconds) live on the dashboard.

---

## Architecture

```
Sensor (125 Hz) → RingBuffer → WindowBuffer → SignalProcessor → GctModel → UI
   ax,ay,az        500 cap      250/125       detrend+filter    pure Kotlin  GCT card
                                  50% overlap   +normalize       clamp+smooth  + latency
                                                              ← latency measured →
```

### Pipeline Components

| Component | File | Role |
|-----------|------|------|
| `RingBuffer` | `gct/RingBuffer.kt` | Thread-safe circular buffer (500 samples, 4s at 125Hz) |
| `WindowBuffer` | `gct/WindowBuffer.kt` | Emits windows of 250 samples every 125 (50% overlap) |
| `SignalProcessor` | `gct/SignalProcessor.kt` | Detrend → bandpass SOS → magnitude → Z-score normalize |
| `GctModel` | `gct/GctModel.kt` | Pure-Kotlin CNN inference + clamp + moving-average smooth |
| `GctPipeline` | `gct/GctPipeline.kt` | Orchestrator: config loading, calibration, activity gate, latency measurement |
| `GctChartView` | `gct/GctChartView.kt` | Dual-line real-time chart (smoothed + raw) with auto-scaling |

### Signal Processing Steps (per window)

1. **Detrend** — remove per-channel mean
2. **Bandpass filter** — forward-only SOS (0.5–20 Hz, 4th-order Butterworth)
3. **Magnitude** — `√(ax² + ay² + az²)` from filtered signals
4. **Z-score normalize** — `(x - μ) / σ` using training-set stats, clipped to ±5σ

### Model

- **Architecture:** 1D CNN (Conv1D-fused → ReLU → MaxPool × 3 → AvgPool → FC)
- **Input:** (1, 250, 4) — 4 channels: ax, ay, az, magnitude
- **Output:** scalar GCT in milliseconds
- **Runtime:** Pure Kotlin matrix math (no ML library required)
- **Parameters:** 45,156 (BatchNorm folded into Conv layers)
- **Inference time:** < 1ms per window on modern Android devices
- **Post-processing:** clamp to [200, 600] ms, 5-window moving average

---

## Configuration

All pipeline parameters are in `assets/gct_config.json`:

```json
{
  "model_file": "model_weights.json",
  "signal": { "sos_coefficients": [...] },
  "windowing": { "window_size": 250, "stride": 125 },
  "normalization": { "means": [...], "stds": [...], "clip_std": 5.0 },
  "postprocessing": { "gct_min_ms": 200, "gct_max_ms": 600, "smoothing_window": 5 }
}
```

SOS coefficients are pre-computed from `scipy.signal.butter(order=4, [0.5, 20], btype='band', fs=125, output='sos')`.

---

## Modes of Operation

### Live Recording Mode
GCT predictions appear automatically during recording. The GCT card shows:
- **Smoothed GCT** — 5-window moving average (clinically meaningful value)
- **Raw GCT** — single-window CNN prediction (diagnostic insight)
- **Latency** — end-to-end inference time (signal processing + CNN forward pass)
- **Window count** — total inference count

### GCT Preview Mode ("Test GCT")
Tap the "Test GCT" button on the dashboard to run the pipeline without recording.
Useful for quick testing. Sensor is registered at 8000 μs (~125 Hz).

### CSV Replay Validation
Navigate to **☰ → CSV Replay** to replay a recorded CSV through the pipeline.
- Select a CSV from saved recordings
- Run offline replay (same preprocessing + inference)
- View per-window predictions, summary statistics
- Export results CSV for comparison with `validate_android.py`

---

## Validation

### Python Reference Script

```bash
# Generate Python reference predictions for a recording
python validate_android.py recording.csv

# Compare Python vs Android outputs
python validate_android.py recording.csv android_replay_results.csv
```

The validation script uses **forward-only** `sosfilt` (NOT `filtfilt`) and **pure-numpy CNN inference** (same math as Kotlin) to match the Android pipeline exactly. Expected difference: < 5 ms per window.

---

## Build

No external ML dependencies. Standard Android libraries only:

```kotlin
// build.gradle.kts — no ML runtime needed
dependencies {
    implementation("androidx.core:core-ktx:1.12.0")
    implementation("androidx.appcompat:appcompat:1.6.1")
    implementation("com.google.android.material:material:1.11.0")
}
```

Assets required:
- `model_weights.json` — CNN weights with BatchNorm fused into Conv layers
- `gct_config.json` — pipeline configuration (filter coefficients, normalization stats)

Build via Android Studio: **Build → Make Project**.

---

## Files

```
android-app/app/src/main/
├── assets/
│   ├── model_weights.json          # CNN weights (BN-fused, ~950KB)
│   └── gct_config.json             # Pipeline configuration
├── java/com/gctestimation/accelrecorder/
│   ├── gct/
│   │   ├── RingBuffer.kt           # Circular sample buffer
│   │   ├── WindowBuffer.kt         # Sliding window logic
│   │   ├── SignalProcessor.kt      # Preprocessing pipeline
│   │   ├── GctModel.kt             # Pure-Kotlin CNN inference
│   │   └── GctPipeline.kt          # Pipeline orchestrator
│   ├── MainActivity.kt             # Main dashboard + sensor
│   └── CsvReplayActivity.kt        # Offline validation tool
└── res/layout/
    ├── activity_main.xml
    └── activity_csv_replay.xml

Python scripts (project root):
├── export_weights.py                # PyTorch → JSON weight exporter
├── validate_android.py              # Cross-platform validation
├── preprocess.py                    # Training preprocessing
└── train.py                         # Model training
```

---

## Retraining Workflow

1. Collect new data with Gait Logger → `recording_outputs/`
2. Run `python preprocess.py` → `output_v3/`
3. Run `python train.py` → `output_v3/models/`
4. Run `python export_weights.py` → `model_weights.json` in assets
5. Rebuild APK in Android Studio
6. Validate with CSV Replay + `validate_android.py`

---

## Limitations

- GCT labels from heuristic accelerometer signal processing (no force plate reference)
- 3 subjects — limited cross-subject generalization
- Walking-only data (no running, stairs, etc.)
- Model accuracy: ~27ms MAE, R² ~0.33 (research-grade, not medical-grade)
