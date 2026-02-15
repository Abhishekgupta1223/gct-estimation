"""
Validate Android GCT predictions against Python reference pipeline.

Usage:
    python validate_android.py <recording_csv> [android_replay_csv]

This script:
  1. Loads a raw recording CSV (timestamp_ms, ax, ay, az)
  2. Runs the SAME preprocessing + inference pipeline used on Android
  3. Outputs per-window GCT predictions
  4. If android_replay_csv is provided, compares per-window predictions

The Android pipeline must match this script's output within numerical tolerance.
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.signal import sosfilt

BASE = os.path.dirname(os.path.abspath(__file__))
DEPLOY = os.path.join(BASE, 'output_v3', 'deploy')
ASSETS = os.path.join(BASE, 'android-app', 'app', 'src', 'main', 'assets')


# ─── Model loading (pure numpy, matches Kotlin GctModel) ────────────
def load_model_weights():
    """Load model weights JSON (same file used by Android)."""
    path = os.path.join(ASSETS, 'model_weights.json')
    if not os.path.exists(path):
        path = os.path.join(DEPLOY, 'model_weights.json')
    with open(path) as f:
        return json.load(f)


def parse_conv_layer(layer):
    """Parse a conv1d layer from JSON into weight/bias arrays."""
    out_ch = layer['out_channels']
    in_ch = layer['in_channels']
    k = layer['kernel_size']
    w = np.array(layer['weight'], dtype=np.float32).reshape(out_ch, in_ch, k)
    b = np.array(layer['bias'], dtype=np.float32)
    return w, b, layer['padding']


def parse_linear_layer(layer):
    """Parse a linear layer from JSON into weight/bias arrays."""
    out_f = layer['out_features']
    in_f = layer['in_features']
    w = np.array(layer['weight'], dtype=np.float32).reshape(out_f, in_f)
    b = np.array(layer['bias'], dtype=np.float32)
    return w, b


def conv1d_np(x, w, b, padding):
    """1D convolution. x: (C_in, L), w: (C_out, C_in, K), b: (C_out,)"""
    c_out, c_in, k = w.shape
    if padding > 0:
        x = np.pad(x, ((0, 0), (padding, padding)), mode='constant')
    L_out = x.shape[1] - k + 1
    y = np.zeros((c_out, L_out), dtype=np.float32)
    for oc in range(c_out):
        for ic in range(c_in):
            for j in range(L_out):
                y[oc, j] += np.dot(x[ic, j:j+k], w[oc, ic])
        y[oc] += b[oc]
    return y


def forward_numpy(inp, model_data):
    """Full CNN forward pass in pure numpy. inp: (250, 4)"""
    layers = model_data['layers']
    
    # Parse all layers
    conv_layers = []
    fc_layers = []
    for layer in layers:
        if layer['type'] == 'conv1d':
            conv_layers.append(parse_conv_layer(layer))
        elif layer['type'] == 'linear':
            fc_layers.append(parse_linear_layer(layer))
    
    # Channels first: (4, 250)
    x = inp.T.astype(np.float32)
    
    # Conv blocks: Conv → ReLU → MaxPool(2)
    for w, b, pad in conv_layers:
        x = conv1d_np(x, w, b, pad)
        x = np.maximum(x, 0)  # ReLU
        c, L = x.shape
        x = x.reshape(c, L // 2, 2).max(axis=2)  # MaxPool(2)
    
    # Global average pool
    x = x.mean(axis=1)  # (128,)
    
    # FC1 → ReLU
    w1, b1 = fc_layers[0]
    x = np.maximum(w1 @ x + b1, 0)
    
    # FC2
    w2, b2 = fc_layers[1]
    x = w2 @ x + b2
    
    return float(x[0])


# ─── Signal preprocessing (matches Android SignalProcessor) ──────────
def load_config():
    """Load deployment config (same one used by Android)."""
    path = os.path.join(ASSETS, 'gct_config.json')
    if not os.path.exists(path):
        path = os.path.join(DEPLOY, 'gct_config.json')
    with open(path) as f:
        return json.load(f)


def preprocess_window(samples_ax, samples_ay, samples_az, sos, means, stds, clip_std):
    """
    Preprocess a single window — matches Android SignalProcessor.processWindow().

    Steps:
      1. Detrend (remove mean per channel)
      2. Forward-only SOS bandpass filter
      3. Compute magnitude
      4. Z-score normalize + clip
    """
    n = len(samples_ax)
    assert n == 250, f"Window must be 250 samples, got {n}"

    ax = samples_ax - np.mean(samples_ax)
    ay = samples_ay - np.mean(samples_ay)
    az = samples_az - np.mean(samples_az)

    ax_f = sosfilt(sos, ax)
    ay_f = sosfilt(sos, ay)
    az_f = sosfilt(sos, az)

    mag = np.sqrt(ax_f**2 + ay_f**2 + az_f**2)

    channels = np.stack([ax_f, ay_f, az_f, mag], axis=-1).astype(np.float32)
    for ch in range(4):
        channels[:, ch] = (channels[:, ch] - means[ch]) / stds[ch]
        channels[:, ch] = np.clip(channels[:, ch], -clip_std, clip_std)

    return channels


# ─── Pipeline ────────────────────────────────────────────────────────
def run_reference_pipeline(csv_path, config, model_data):
    """Run the reference Python pipeline on a recording CSV."""
    df = pd.read_csv(csv_path)
    assert 'timestamp_ms' in df.columns and 'ax' in df.columns

    ax_all = df['ax'].values.astype(np.float64)
    ay_all = df['ay'].values.astype(np.float64)
    az_all = df['az'].values.astype(np.float64)

    sos = np.array(config['signal']['sos_coefficients'])
    means = np.array(config['normalization']['means'])
    stds = np.array(config['normalization']['stds'])
    clip_std = config['normalization']['clip_std']

    window_size = config['windowing']['window_size']
    stride = config['windowing']['stride']
    smoothing_window = config['postprocessing']['smoothing_window']
    gct_min = config['postprocessing']['gct_min_ms']
    gct_max = config['postprocessing']['gct_max_ms']

    results = []
    window_count = 0
    samples_since_emit = 0
    recent_predictions = []

    for i in range(len(ax_all)):
        samples_since_emit += 1
        threshold = window_size if window_count == 0 else stride

        if samples_since_emit >= threshold and (i + 1) >= window_size:
            samples_since_emit = 0
            start = i - window_size + 1
            if start < 0:
                continue

            window_ax = ax_all[start:i + 1]
            window_ay = ay_all[start:i + 1]
            window_az = az_all[start:i + 1]
            if len(window_ax) != window_size:
                continue

            processed = preprocess_window(window_ax, window_ay, window_az,
                                         sos, means, stds, clip_std)

            raw_gct = forward_numpy(processed, model_data)
            raw_gct = max(gct_min, min(gct_max, raw_gct))

            recent_predictions.append(raw_gct)
            if len(recent_predictions) > smoothing_window:
                recent_predictions.pop(0)
            smoothed_gct = np.mean(recent_predictions)

            results.append({
                'window_index': window_count,
                'start_sample': start,
                'raw_gct_ms': round(raw_gct, 2),
                'smoothed_gct_ms': round(smoothed_gct, 2)
            })
            window_count += 1

    return pd.DataFrame(results)


def compare_results(python_df, android_df):
    """Compare Python and Android results per window."""
    print(f"\n{'='*60}")
    print("VALIDATION COMPARISON: Python vs Android")
    print(f"{'='*60}")

    n_py = len(python_df)
    n_and = len(android_df)
    n_compare = min(n_py, n_and)

    print(f"  Python windows:  {n_py}")
    print(f"  Android windows: {n_and}")
    print(f"  Comparing first: {n_compare}")

    if n_compare == 0:
        print("  No windows to compare!")
        return

    py_raw = python_df['raw_gct_ms'].values[:n_compare]
    and_raw = android_df['raw_gct_ms'].values[:n_compare]
    diff_raw = np.abs(py_raw - and_raw)

    print(f"\n  Raw GCT differences:")
    print(f"    Max abs diff:  {diff_raw.max():.2f} ms")
    print(f"    Mean abs diff: {diff_raw.mean():.2f} ms")
    print(f"    Median:        {np.median(diff_raw):.2f} ms")

    py_smooth = python_df['smoothed_gct_ms'].values[:n_compare]
    and_smooth = android_df['smoothed_gct_ms'].values[:n_compare]
    diff_smooth = np.abs(py_smooth - and_smooth)

    print(f"\n  Smoothed GCT differences:")
    print(f"    Max abs diff:  {diff_smooth.max():.2f} ms")
    print(f"    Mean abs diff: {diff_smooth.mean():.2f} ms")

    threshold = 5.0
    if diff_raw.max() < threshold:
        print(f"\n  PASS: All differences < {threshold} ms")
    else:
        print(f"\n  DIFFERENCES > {threshold} ms detected")
        worst = np.argsort(diff_raw)[-5:][::-1]
        print("  Worst windows:")
        for idx in worst:
            print(f"    Window {idx}: Python={py_raw[idx]:.2f}, Android={and_raw[idx]:.2f}, Diff={diff_raw[idx]:.2f}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python validate_android.py <recording.csv> [android_replay.csv]")
        print("\nExamples:")
        print("  python validate_android.py recording_outputs/raw_V1/S01_T01_walking.csv")
        print("  python validate_android.py recording.csv android_replay.csv")
        sys.exit(1)

    csv_path = sys.argv[1]
    if not os.path.exists(csv_path):
        print(f"ERROR: File not found: {csv_path}")
        sys.exit(1)

    config = load_config()
    model_data = load_model_weights()
    print(f"Config loaded: window={config['windowing']['window_size']}, "
          f"stride={config['windowing']['stride']}")
    print(f"Model loaded: {model_data['architecture']}, params={model_data['total_params']}")

    print(f"\nProcessing: {csv_path}")
    python_results = run_reference_pipeline(csv_path, config, model_data)
    print(f"  Generated {len(python_results)} windows")

    if len(python_results) > 0:
        raw_values = python_results['raw_gct_ms'].values
        print(f"  Mean GCT: {raw_values.mean():.1f} ms")
        print(f"  Std GCT:  {raw_values.std():.1f} ms")
        print(f"  Range:    [{raw_values.min():.1f}, {raw_values.max():.1f}] ms")

    out_path = csv_path.replace('.csv', '_python_reference.csv')
    python_results.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")

    if len(sys.argv) >= 3:
        android_path = sys.argv[2]
        if os.path.exists(android_path):
            android_results = pd.read_csv(android_path)
            compare_results(python_results, android_results)
        else:
            print(f"  WARNING: Android results file not found: {android_path}")

    print("\nDone.")


if __name__ == '__main__':
    main()
