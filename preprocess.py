"""
GCT Estimation Pipeline v3 — Preprocessing
============================================
Research-grade preprocessing pipeline: data ingestion, validation,
signal cleaning, gait event detection, GCT labels, windowing,
random splitting (80/20), and normalization.

Parts covered: 2, 3, 4, 5, 6, 7, 8 of the spec.

Usage:
    python preprocess.py
"""

import os, json, re, logging, shutil
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from scipy.interpolate import interp1d
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

# ─── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger('GCTv3')

# ─── Config ───────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(BASE, 'config.json')))
RAW_DIR = os.path.join(BASE, CFG['paths']['raw_dir'])
META_CSV = os.path.join(BASE, CFG['paths']['metadata_csv'])
OUT = os.path.join(BASE, CFG['paths']['output_dir'])
PLOTS = os.path.join(OUT, 'plots')
ARTIFACTS = os.path.join(OUT, 'artifacts')
np.random.seed(CFG['random_seed'])


# ══════════════════════════════════════════════════════════════════════
# PART 2: DATA INGESTION
# ══════════════════════════════════════════════════════════════════════

def ingest_data():
    """Scan raw directory, parse filenames, build inventory."""
    log.info("=" * 60)
    log.info("PART 2: DATA INGESTION")
    log.info("=" * 60)

    pattern = re.compile(r'^(S\d+)_(T\d+)_(\w+)_(\d{8}_\d{6})_(\d+)s_(\d+)Hz\.csv$')
    meta = pd.read_csv(META_CSV)
    valid_fnames = set(meta[meta['valid'] == True]['filename'].values)

    rows = []
    for f in sorted(os.listdir(RAW_DIR)):
        if not f.endswith('.csv'):
            continue
        m = pattern.match(f)
        if not m:
            log.warning(f"  Skipping unrecognized: {f}")
            continue

        fpath = os.path.join(RAW_DIR, f)
        df = pd.read_csv(fpath)
        ts = df['timestamp_ms'].values
        dur = (ts[-1] - ts[0]) / 1000.0
        fs_actual = 1000.0 / np.median(np.diff(ts[ts > 0]))

        rows.append({
            'subject_id': m.group(1),
            'trial_id': m.group(2),
            'filename': f,
            'filepath': fpath,
            'n_samples': len(df),
            'duration_sec': round(dur, 2),
            'inferred_fs': round(fs_actual, 1),
            'valid_in_metadata': f in valid_fnames,
        })

    inv = pd.DataFrame(rows)
    valid_inv = inv[inv['valid_in_metadata']].reset_index(drop=True)

    log.info(f"  Total CSVs: {len(inv)}")
    log.info(f"  Valid CSVs: {len(valid_inv)}")
    log.info(f"  Subjects: {sorted(valid_inv['subject_id'].unique())}")
    log.info(f"  Trials per subject:")
    for s in sorted(valid_inv['subject_id'].unique()):
        cnt = (valid_inv['subject_id'] == s).sum()
        log.info(f"    {s}: {cnt} trials")
    log.info(f"  Sample counts: min={valid_inv['n_samples'].min()}, "
             f"max={valid_inv['n_samples'].max()}, "
             f"mean={valid_inv['n_samples'].mean():.0f}")

    return valid_inv


# ══════════════════════════════════════════════════════════════════════
# PART 3: SIGNAL VALIDATION
# ══════════════════════════════════════════════════════════════════════

def validate_signals(inventory):
    """Validate each file. Return valid files list + invalid report."""
    log.info("\n" + "=" * 60)
    log.info("PART 3: SIGNAL VALIDATION")
    log.info("=" * 60)

    sig = CFG['signal']
    valid_files = []
    invalid_files = []

    for _, row in inventory.iterrows():
        fname = row['filename']
        report = {'filename': fname, 'subject_id': row['subject_id'],
                  'trial_id': row['trial_id'], 'issues': []}

        try:
            df = pd.read_csv(row['filepath'])
        except Exception as e:
            report['issues'].append(f"Read error: {e}")
            invalid_files.append(report)
            continue

        # Column check
        required = ['timestamp_ms', 'ax', 'ay', 'az']
        missing = [c for c in required if c not in df.columns]
        if missing:
            report['issues'].append(f"Missing columns: {missing}")
            invalid_files.append(report)
            continue

        ts = df['timestamp_ms'].values.astype(float)
        n = len(df)

        # NaN check
        nan_count = df[['ax', 'ay', 'az']].isna().sum().sum()
        if nan_count > 0:
            report['issues'].append(f"NaN: {nan_count}")
            # Small NaN gaps: interpolate
            if nan_count < n * 0.01:
                df = df.interpolate(method='linear').bfill().ffill()
                report['issues'][-1] += " (interpolated)"
            else:
                invalid_files.append(report)
                continue

        # Inf check
        inf_count = np.isinf(df[['ax', 'ay', 'az']].values).sum()
        if inf_count > 0:
            report['issues'].append(f"Inf: {inf_count}")
            invalid_files.append(report)
            continue

        # Monotonic timestamps
        diffs = np.diff(ts)
        non_mono = (diffs <= 0).sum()
        if non_mono > 0:
            report['issues'].append(f"Non-monotonic: {non_mono}")

        # Sampling rate check
        valid_diffs = diffs[diffs > 0]
        if len(valid_diffs) == 0:
            report['issues'].append("No valid timestamp diffs")
            invalid_files.append(report)
            continue
        actual_fs = 1000.0 / np.median(valid_diffs)
        if abs(actual_fs - sig['target_fs_hz']) / sig['target_fs_hz'] > 0.10:
            report['issues'].append(f"Sampling rate {actual_fs:.1f} Hz deviates >10%")

        # Duration
        dur = (ts[-1] - ts[0]) / 1000.0
        if dur < sig['min_duration_s']:
            report['issues'].append(f"Too short: {dur:.1f}s")
            invalid_files.append(report)
            continue

        # Spike check
        for axis in ['ax', 'ay', 'az']:
            vals = df[axis].values
            n_spikes = (np.abs(vals) > sig['spike_threshold_g'] * 9.81).sum()
            if n_spikes > 10:
                report['issues'].append(f"Spikes in {axis}: {n_spikes}")

        # Flatline check
        for axis in ['ax', 'ay', 'az']:
            vals = df[axis].values
            dv = np.diff(vals)
            max_run = 0
            run = 0
            for v in (dv == 0):
                if v:
                    run += 1
                    max_run = max(max_run, run)
                else:
                    run = 0
            if max_run >= sig['flatline_min_samples']:
                report['issues'].append(f"Flatline in {axis}: {max_run}")

        # Accept
        valid_files.append({
            'filename': fname,
            'subject_id': row['subject_id'],
            'trial_id': row['trial_id'],
            'filepath': row['filepath'],
            'n_samples': n,
            'duration_sec': round(dur, 2),
            'fs_actual': round(actual_fs, 1),
            'issues': report['issues'],
            'df': df,
        })
        if report['issues']:
            log.info(f"  WARN {fname}: {report['issues']}")

    log.info(f"  Valid: {len(valid_files)} / {len(inventory)}")
    if invalid_files:
        log.warning(f"  Invalid: {len(invalid_files)}")
        for r in invalid_files:
            log.warning(f"    {r['filename']}: {r['issues']}")

    return valid_files, invalid_files


# ══════════════════════════════════════════════════════════════════════
# PART 4: SIGNAL PREPROCESSING
# ══════════════════════════════════════════════════════════════════════

def butter_filter(data, cutoff, fs, order, btype):
    """Apply Butterworth filter."""
    nyq = 0.5 * fs
    if isinstance(cutoff, (list, tuple)):
        Wn = [max(0.001, min(0.999, c / nyq)) for c in cutoff]
    else:
        Wn = max(0.001, min(0.999, cutoff / nyq))
    b, a = butter(order, Wn, btype=btype)
    return filtfilt(b, a, data)


def preprocess_signal(df):
    """Clean signal: resample, detrend, bandpass, compute magnitude."""
    sig = CFG['signal']
    fs = sig['target_fs_hz']
    order = sig['filter_order']

    ts_raw = df['timestamp_ms'].values.astype(float)
    ax_raw = df['ax'].values.astype(float)
    ay_raw = df['ay'].values.astype(float)
    az_raw = df['az'].values.astype(float)

    # Resample to uniform grid
    dt_ms = 1000.0 / fs
    ts_uniform = np.arange(ts_raw[0], ts_raw[-1], dt_ms)
    ax_u = interp1d(ts_raw, ax_raw, kind='linear', fill_value='extrapolate')(ts_uniform)
    ay_u = interp1d(ts_raw, ay_raw, kind='linear', fill_value='extrapolate')(ts_uniform)
    az_u = interp1d(ts_raw, az_raw, kind='linear', fill_value='extrapolate')(ts_uniform)

    # Detrend: high-pass to remove gravity + slow drift
    hp = sig['highpass_cutoff_hz']
    ax_dt = butter_filter(ax_u, hp, fs, order, 'highpass')
    ay_dt = butter_filter(ay_u, hp, fs, order, 'highpass')
    az_dt = butter_filter(az_u, hp, fs, order, 'highpass')

    # Bandpass filter
    bp = [sig['bandpass_low_hz'], sig['bandpass_high_hz']]
    ax_bp = butter_filter(ax_dt, bp, fs, order, 'bandpass')
    ay_bp = butter_filter(ay_dt, bp, fs, order, 'bandpass')
    az_bp = butter_filter(az_dt, bp, fs, order, 'bandpass')

    # Magnitude
    mag = np.sqrt(ax_bp**2 + ay_bp**2 + az_bp**2)

    # Verify no NaN/Inf
    for name, arr in [('ax', ax_bp), ('ay', ay_bp), ('az', az_bp), ('mag', mag)]:
        assert not np.any(np.isnan(arr)), f"NaN in {name}"
        assert not np.any(np.isinf(arr)), f"Inf in {name}"

    return {
        'timestamps': ts_uniform,
        'ax': ax_bp, 'ay': ay_bp, 'az': az_bp, 'mag': mag,
        'fs': fs, 'n_samples': len(ts_uniform)
    }


# ══════════════════════════════════════════════════════════════════════
# PART 5: GAIT EVENT DETECTION
# ══════════════════════════════════════════════════════════════════════

def autocorr_stride(signal, fs):
    """Estimate stride period via autocorrelation."""
    n = min(len(signal), int(4.0 * fs))
    start = max(0, len(signal) // 2 - n // 2)
    seg = signal[start:start + n]
    seg = seg - seg.mean()

    acf = np.correlate(seg, seg, mode='full')
    acf = acf[len(acf)//2:]
    acf = acf / (acf[0] + 1e-10)

    min_lag = int(0.35 * fs)
    max_lag = min(int(1.5 * fs), len(acf))
    search = acf[min_lag:max_lag]
    if len(search) < 5:
        return 0.5
    return (np.argmax(search) + min_lag) / fs


def detect_gait_events(cleaned):
    """Detect gait events using magnitude-based step detection.

    Approach:
      1. Find step peaks on magnitude signal (robust across orientations)
      2. For each consecutive pair of step peaks (= one gait cycle):
         - HS = deepest valley of vertical accel in first half of cycle
         - TO = deepest valley of vertical accel in second half of cycle
      3. GCT = TO_time - HS_time
    """
    ev = CFG['gait_events']
    fs = cleaned['fs']
    mag = cleaned['mag']
    ay = cleaned['ay']
    ts = cleaned['timestamps']
    n = len(mag)

    min_dist = int(ev['min_step_interval_s'] * fs)
    boundary = int(0.5 * fs)  # skip first/last 0.5s

    # --- Step 1: Adaptive prominence on magnitude ---
    if ev.get('prominence_method', 'median') == 'median':
        prom = max(np.median(mag) * ev.get('prominence_factor', 0.4), 0.3)
    else:
        prom = max(np.std(mag) * ev.get('prominence_factor', 0.4), 0.3)

    step_peaks, props = find_peaks(mag, distance=min_dist, prominence=prom)

    # Filter out peaks too close to signal boundaries
    step_peaks = step_peaks[(step_peaks >= boundary) & (step_peaks <= n - boundary)]

    if len(step_peaks) < 2:
        return [], step_peaks.tolist()

    # --- Step 2: Find HS and TO within each gait cycle ---
    hs_frac = ev.get('hs_search_fraction', 0.5)
    to_frac = ev.get('to_search_fraction', 0.5)

    events = []
    for k in range(len(step_peaks) - 1):
        p1, p2 = step_peaks[k], step_peaks[k + 1]
        cycle_len = p2 - p1

        if cycle_len < int(0.3 * fs) or cycle_len > int(1.5 * fs):
            continue  # skip abnormal cycle lengths

        # HS: deepest valley of ay in first portion of cycle
        hs_end = p1 + int(cycle_len * hs_frac)
        hs_seg = ay[p1:hs_end]
        if len(hs_seg) < 3:
            continue
        hs_local = np.argmin(hs_seg)
        hs_idx = p1 + hs_local

        # TO: deepest valley of ay in last portion of cycle
        to_start = p2 - int(cycle_len * to_frac)
        to_seg = ay[to_start:p2]
        if len(to_seg) < 3:
            continue
        to_local = np.argmin(to_seg)
        to_idx = to_start + to_local

        # Ensure HS comes before TO
        if hs_idx >= to_idx:
            continue

        events.append({
            'hs_sample': int(hs_idx),
            'to_sample': int(to_idx),
            'hs_time_ms': float(ts[hs_idx]),
            'to_time_ms': float(ts[to_idx]),
            'type': 'gait_cycle',
            'cycle_start': int(p1),
            'cycle_end': int(p2),
        })

    return events, step_peaks.tolist()


def compute_gct_labels(events):
    """Compute GCT from gait cycle events. Filter for plausibility."""
    ev = CFG['gait_events']
    gct_min, gct_max = ev['gct_min_ms'], ev['gct_max_ms']

    records = []
    for e in events:
        gct = e['to_time_ms'] - e['hs_time_ms']
        valid = gct_min <= gct <= gct_max
        records.append({
            'hs_sample': e['hs_sample'], 'to_sample': e['to_sample'],
            'hs_time_ms': e['hs_time_ms'], 'to_time_ms': e['to_time_ms'],
            'gct_ms': gct, 'valid': valid
        })

    # IQR outlier removal
    if records:
        valid_gcts = [r['gct_ms'] for r in records if r['valid']]
        if len(valid_gcts) >= 5:
            q1, q3 = np.percentile(valid_gcts, 25), np.percentile(valid_gcts, 75)
            iqr_val = q3 - q1
            lo = q1 - ev['gct_outlier_iqr_factor'] * iqr_val
            hi = q3 + ev['gct_outlier_iqr_factor'] * iqr_val
            for r in records:
                if r['valid'] and not (lo <= r['gct_ms'] <= hi):
                    r['valid'] = False

    return records


# ══════════════════════════════════════════════════════════════════════
# PART 6: WINDOWING
# ══════════════════════════════════════════════════════════════════════

def create_windows(cleaned, gct_records, filename, subject_id, trial_id):
    """Create 250-sample, 4-channel windows with GCT labels."""
    wcfg = CFG['windowing']
    win_sz = wcfg['window_size_samples']
    stride = wcfg['stride_samples']
    n = cleaned['n_samples']

    signal = np.column_stack([cleaned['ax'], cleaned['ay'],
                              cleaned['az'], cleaned['mag']])
    valid_gcts = [r for r in gct_records if r['valid']]

    windows, labels, meta = [], [], []
    start = 0
    while start + win_sz <= n:
        end = start + win_sz
        win = signal[start:end]

        if np.isnan(win).sum() / win.size > (1 - wcfg['min_valid_ratio']):
            start += stride
            continue

        # Find valid GCTs within this window (both HS and TO inside)
        win_gcts = [r['gct_ms'] for r in valid_gcts
                    if start <= r['hs_sample'] < end and start <= r['to_sample'] < end]

        if not win_gcts:
            start += stride
            continue

        windows.append(win.astype(np.float32))
        labels.append(float(np.mean(win_gcts)))
        meta.append({
            'subject_id': subject_id, 'trial_id': trial_id,
            'filename': filename, 'window_index': len(meta),
            'start_sample': start, 'end_sample': end,
            'start_time_ms': float(cleaned['timestamps'][start]),
            'n_steps': len(win_gcts),
            'gct_ms': round(np.mean(win_gcts), 2),
        })
        start += stride

    return windows, labels, meta


# ══════════════════════════════════════════════════════════════════════
# VISUALIZATION (for event detection verification)
# ══════════════════════════════════════════════════════════════════════

def plot_events(cleaned, events, gct_records, step_peaks, fname, path):
    """Plot signal + detected events + GCT spans."""
    fig, axes = plt.subplots(3, 1, figsize=(18, 12), gridspec_kw={'height_ratios': [1, 1, 0.6]})
    ts = cleaned['timestamps']
    t = (ts - ts[0]) / 1000.0

    ca, cb, cc, cm = '#E06C75', '#61AFEF', '#98C379', '#C678DD'
    chs, cto, cstep = '#E5C07B', '#56B6C2', '#FF6B6B'

    # Plot 1: 3-axis
    axes[0].plot(t, cleaned['ax'], color=ca, lw=0.6, alpha=0.8, label='ax')
    axes[0].plot(t, cleaned['ay'], color=cb, lw=0.6, alpha=0.8, label='ay')
    axes[0].plot(t, cleaned['az'], color=cc, lw=0.6, alpha=0.8, label='az')
    axes[0].set_ylabel('Accel (m/s²)'); axes[0].set_title(f'{fname} - Cleaned 3-Axis', fontweight='bold')
    axes[0].legend(loc='upper right'); axes[0].grid(True, alpha=0.2)

    # Plot 2: Magnitude + step peaks + HS/TO
    axes[1].plot(t, cleaned['mag'], color=cm, lw=0.7)

    # Step peaks (magnitude)
    if step_peaks:
        sp = np.array(step_peaks)
        sp = sp[sp < len(t)]
        axes[1].plot(t[sp], cleaned['mag'][sp], 'o', color=cstep, ms=4,
                    label=f'Steps ({len(sp)})', zorder=4, alpha=0.7)

    # HS and TO from gait cycle events
    if events:
        hs_t = [(e['hs_time_ms'] - ts[0]) / 1000 for e in events]
        hs_v = [cleaned['ay'][min(e['hs_sample'], len(cleaned['ay'])-1)] for e in events]
        to_t = [(e['to_time_ms'] - ts[0]) / 1000 for e in events]
        to_v = [cleaned['ay'][min(e['to_sample'], len(cleaned['ay'])-1)] for e in events]
        # Overlay on ay in subplot 0
        axes[0].plot(hs_t, hs_v, '^', color=chs, ms=4, label=f'HS ({len(events)})', zorder=5)
        axes[0].plot(to_t, to_v, 'v', color=cto, ms=4, label=f'TO ({len(events)})', zorder=5)
        axes[0].legend(loc='upper right')

    axes[1].set_ylabel('Magnitude'); axes[1].set_title('Magnitude + Step Peaks', fontweight='bold')
    axes[1].legend(loc='upper right'); axes[1].grid(True, alpha=0.2)

    # Plot 3: GCT histogram
    valid_gcts = [r['gct_ms'] for r in gct_records if r['valid']]
    if valid_gcts:
        axes[2].hist(valid_gcts, bins=20, color=cm, edgecolor='white', alpha=0.8)
        axes[2].axvline(np.mean(valid_gcts), color=chs, ls='--', lw=2,
                       label=f'Mean: {np.mean(valid_gcts):.0f} ms')
        axes[2].set_xlabel('GCT (ms)'); axes[2].set_ylabel('Count')
        axes[2].set_title(f'GCT Distribution ({len(valid_gcts)} valid steps)', fontweight='bold')
        axes[2].legend(); axes[2].grid(True, alpha=0.2, axis='y')

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()


def plot_summary(all_gct_df, y_train, y_test, meta_all, path):
    """Pipeline summary plot."""
    fig = plt.figure(figsize=(20, 10))
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.3)
    ct, cte, ca = '#61AFEF', '#E5C07B', '#C678DD'
    colors_sub = {'S01': '#E06C75', 'S02': '#61AFEF', 'S03': '#98C379'}

    # 1. Overall GCT dist
    ax1 = fig.add_subplot(gs[0, 0])
    valid = all_gct_df[all_gct_df['valid'] == True]
    if len(valid) > 0:
        ax1.hist(valid['gct_ms'], bins=30, color=ca, edgecolor='white', alpha=0.8)
        ax1.axvline(valid['gct_ms'].mean(), color='#E06C75', ls='--', lw=2,
                   label=f'Mean: {valid["gct_ms"].mean():.0f}')
    ax1.set_xlabel('GCT (ms)'); ax1.set_title('All Valid GCTs', fontweight='bold')
    ax1.legend(); ax1.grid(True, alpha=0.2, axis='y')

    # 2. GCT by subject
    ax2 = fig.add_subplot(gs[0, 1])
    subjects = sorted(valid['subject_id'].unique())
    data = [valid[valid['subject_id'] == s]['gct_ms'].values for s in subjects]
    bp = ax2.boxplot(data, labels=subjects, patch_artist=True, widths=0.6)
    for i, patch in enumerate(bp['boxes']):
        patch.set_facecolor(list(colors_sub.values())[i % 3])
        patch.set_alpha(0.7)
    ax2.set_ylabel('GCT (ms)'); ax2.set_title('GCT by Subject', fontweight='bold')
    ax2.grid(True, alpha=0.2, axis='y')

    # 3. Train vs Test distribution
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.hist(y_train, bins=25, color=ct, edgecolor='white', alpha=0.7, label=f'Train (n={len(y_train)})')
    ax3.hist(y_test, bins=25, color=cte, edgecolor='white', alpha=0.7, label=f'Test (n={len(y_test)})')
    ax3.set_xlabel('GCT (ms)'); ax3.set_title('Train vs Test Split', fontweight='bold')
    ax3.legend(); ax3.grid(True, alpha=0.2, axis='y')

    # 4. Steps per file
    ax4 = fig.add_subplot(gs[1, 0])
    spf = valid.groupby('filename').size()
    ax4.bar(range(len(spf)), spf.values, color=ca, edgecolor='white', alpha=0.8)
    ax4.set_xlabel('File Index'); ax4.set_ylabel('Valid Steps')
    ax4.set_title('Steps per Recording', fontweight='bold'); ax4.grid(True, alpha=0.2, axis='y')

    # 5. Window GCT over index
    ax5 = fig.add_subplot(gs[1, 1])
    meta_all_df = pd.DataFrame(meta_all)
    for s in sorted(meta_all_df['subject_id'].unique()):
        sm = meta_all_df[meta_all_df['subject_id'] == s]
        ax5.scatter(range(len(sm)), sm['gct_ms'].values, s=3, alpha=0.4,
                   color=colors_sub.get(s, '#888'), label=s)
    ax5.set_xlabel('Window Index'); ax5.set_ylabel('GCT (ms)')
    ax5.set_title('Window GCTs by Subject', fontweight='bold')
    ax5.legend(); ax5.grid(True, alpha=0.2)

    # 6. Stats
    ax6 = fig.add_subplot(gs[1, 2]); ax6.axis('off')
    txt = (f"Pipeline v3 Summary\n{'='*30}\n\n"
           f"Total valid steps: {len(valid)}\n"
           f"Total windows:     {len(meta_all)}\n"
           f"Train windows:     {len(y_train)}\n"
           f"Test windows:      {len(y_test)}\n\n"
           f"GCT (all valid):\n"
           f"  Mean:   {valid['gct_ms'].mean():.1f} ms\n"
           f"  Std:    {valid['gct_ms'].std():.1f} ms\n"
           f"  Median: {valid['gct_ms'].median():.1f} ms\n\n"
           f"Split: 80/20 random (seed=42)\n"
           f"Normalization: train-only z-score")
    ax6.text(0.1, 0.95, txt, transform=ax6.transAxes, fontfamily='monospace',
            fontsize=11, va='top', bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))

    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


# ══════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 60)
    log.info("GCT ESTIMATION PIPELINE v3")
    log.info("=" * 60)

    for d in [OUT, PLOTS, ARTIFACTS]:
        os.makedirs(d, exist_ok=True)

    # ── Part 2: Ingest ──
    inventory = ingest_data()

    # ── Part 3: Validate ──
    valid_files, invalid_files = validate_signals(inventory)

    # ── Parts 4-6: Process + Detect + Window ──
    log.info("\n" + "=" * 60)
    log.info("PARTS 4-6: PREPROCESS + EVENTS + WINDOWING")
    log.info("=" * 60)

    all_windows, all_labels, all_meta = [], [], []
    all_gct_records = []
    all_events = []
    file_summaries = []

    for i, finfo in enumerate(valid_files):
        # Part 4: Clean signal
        cleaned = preprocess_signal(finfo['df'])

        # Part 5: Detect events + compute GCT
        events, step_peaks = detect_gait_events(cleaned)
        gct_records = compute_gct_labels(events)
        valid_gcts = [r for r in gct_records if r['valid']]

        for r in gct_records:
            r['filename'] = finfo['filename']
            r['subject_id'] = finfo['subject_id']
            r['trial_id'] = finfo['trial_id']
        all_gct_records.extend(gct_records)

        for e in events:
            e['filename'] = finfo['filename']
            e['subject_id'] = finfo['subject_id']
        all_events.extend(events)

        # Part 6: Window
        wins, labs, metas = create_windows(
            cleaned, gct_records, finfo['filename'],
            finfo['subject_id'], finfo['trial_id']
        )
        all_windows.extend(wins)
        all_labels.extend(labs)
        all_meta.extend(metas)

        n_steps = len(step_peaks)
        n_cycles = len(events)

        file_summaries.append({
            'filename': finfo['filename'], 'subject_id': finfo['subject_id'],
            'n_samples': cleaned['n_samples'],
            'n_step_peaks': n_steps, 'n_gait_cycles': n_cycles,
            'n_valid_gct': len(valid_gcts),
            'mean_gct': round(np.mean([r['gct_ms'] for r in valid_gcts]), 1) if valid_gcts else 0,
            'n_windows': len(wins),
        })

        # Plot ALL files for event detection verification
        plot_events(cleaned, events, gct_records, step_peaks, finfo['filename'],
                   os.path.join(PLOTS, finfo['filename'].replace('.csv', '_events.png')))

        if (i + 1) % 10 == 0 or i == len(valid_files) - 1:
            log.info(f"  [{i+1}/{len(valid_files)}] {finfo['filename']}: "
                    f"steps={n_steps}, cycles={n_cycles}, valid_gct={len(valid_gcts)}, wins={len(wins)}")

    X_all = np.array(all_windows, dtype=np.float32)
    y_all = np.array(all_labels, dtype=np.float32)
    log.info(f"\n  Total windows: {X_all.shape[0]}")
    log.info(f"  Window shape:  {X_all.shape}")
    log.info(f"  GCT range:     [{y_all.min():.0f}, {y_all.max():.0f}] ms")
    log.info(f"  GCT mean:      {y_all.mean():.1f} ms, std: {y_all.std():.1f} ms")

    # ── Parts 7-8: Split + Normalize ──
    log.info("\n" + "=" * 60)
    log.info("PARTS 7-8: SPLITTING + NORMALIZATION")
    log.info("=" * 60)

    split = CFG['splitting']
    indices = np.arange(len(X_all))
    train_idx, test_idx = train_test_split(
        indices, test_size=split['test_size'],
        random_state=split['random_state'], shuffle=split['shuffle']
    )

    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    meta_train = [all_meta[i] for i in train_idx]
    meta_test = [all_meta[i] for i in test_idx]

    log.info(f"  Train: {X_train.shape[0]} windows")
    log.info(f"  Test:  {X_test.shape[0]} windows")
    log.info(f"  Train GCT: [{y_train.min():.0f}, {y_train.max():.0f}] mean={y_train.mean():.1f}")
    log.info(f"  Test GCT:  [{y_test.min():.0f}, {y_test.max():.0f}] mean={y_test.mean():.1f}")

    # Normalization: train-only stats
    ncfg = CFG['normalization']
    train_flat = X_train.reshape(-1, X_train.shape[-1])
    means = train_flat.mean(axis=0).astype(float)
    stds = train_flat.std(axis=0).astype(float)
    stds[stds < 1e-8] = 1.0

    X_train_norm = np.clip((X_train - means) / stds, -ncfg['clip_std'], ncfg['clip_std']).astype(np.float32)
    X_test_norm = np.clip((X_test - means) / stds, -ncfg['clip_std'], ncfg['clip_std']).astype(np.float32)

    norm_stats = {
        'method': ncfg['method'], 'per_channel': ncfg['per_channel'],
        'channels': CFG['windowing']['channels'],
        'means': means.tolist(), 'stds': stds.tolist(),
        'clip_std': ncfg['clip_std'], 'computed_from': 'train_only',
        'n_train': int(len(X_train))
    }

    # Sanity checks
    assert X_train_norm.shape[1:] == (250, 4), f"Bad train shape: {X_train_norm.shape}"
    assert X_test_norm.shape[1:] == (250, 4), f"Bad test shape: {X_test_norm.shape}"
    assert not np.any(np.isnan(X_train_norm)), "NaN in X_train"
    assert not np.any(np.isnan(X_test_norm)), "NaN in X_test"
    assert not np.any(np.isnan(y_train)), "NaN in y_train"
    assert not np.any(np.isnan(y_test)), "NaN in y_test"
    log.info("  Sanity checks passed: shapes, no NaN/Inf")

    # ── Save artifacts ──
    log.info("\n" + "=" * 60)
    log.info("SAVING ARTIFACTS")
    log.info("=" * 60)

    np.save(os.path.join(ARTIFACTS, 'X_train.npy'), X_train_norm)
    np.save(os.path.join(ARTIFACTS, 'X_test.npy'), X_test_norm)
    np.save(os.path.join(ARTIFACTS, 'y_train.npy'), y_train)
    np.save(os.path.join(ARTIFACTS, 'y_test.npy'), y_test)

    pd.DataFrame(meta_train).to_csv(os.path.join(ARTIFACTS, 'metadata_train.csv'), index=False)
    pd.DataFrame(meta_test).to_csv(os.path.join(ARTIFACTS, 'metadata_test.csv'), index=False)
    pd.DataFrame(all_meta).to_csv(os.path.join(ARTIFACTS, 'metadata_all.csv'), index=False)

    all_gct_df = pd.DataFrame(all_gct_records)
    all_gct_df.to_csv(os.path.join(ARTIFACTS, 'gct_labels.csv'), index=False)
    pd.DataFrame(all_events).to_csv(os.path.join(ARTIFACTS, 'event_log.csv'), index=False)
    pd.DataFrame(file_summaries).to_csv(os.path.join(ARTIFACTS, 'file_summary.csv'), index=False)

    with open(os.path.join(ARTIFACTS, 'normalization_stats.json'), 'w') as f:
        json.dump(norm_stats, f, indent=2)

    shutil.copy(os.path.join(BASE, 'config.json'), os.path.join(ARTIFACTS, 'config_snapshot.json'))

    split_info = {
        'method': '80/20 random split at window level',
        'test_size': split['test_size'], 'random_state': split['random_state'],
        'n_train': int(len(X_train)), 'n_test': int(len(X_test)),
        'train_indices': train_idx.tolist(), 'test_indices': test_idx.tolist(),
    }
    with open(os.path.join(ARTIFACTS, 'split_info.json'), 'w') as f:
        json.dump(split_info, f, indent=2)

    if invalid_files:
        pd.DataFrame(invalid_files).to_csv(os.path.join(ARTIFACTS, 'invalid_files.csv'), index=False)

    log.info(f"  Saved {len(os.listdir(ARTIFACTS))} artifacts to {ARTIFACTS}")

    # ── Summary plot ──
    plot_summary(all_gct_df, y_train, y_test, all_meta, os.path.join(PLOTS, 'pipeline_summary.png'))

    # ── Final report ──
    log.info("\n" + "=" * 60)
    log.info("PIPELINE v3 COMPLETE")
    log.info("=" * 60)
    log.info(f"  Files processed:  {len(valid_files)}")
    log.info(f"  Gait cycles:      {len(all_events)}")
    log.info(f"  Valid GCT steps:  {len(all_gct_df[all_gct_df['valid'] == True])}")
    log.info(f"  Total windows:    {len(X_all)}")
    log.info(f"  Train windows:    {len(X_train)} (80%)")
    log.info(f"  Test windows:     {len(X_test)} (20%)")
    log.info(f"  Window shape:     (N, 250, 4)")
    log.info(f"  GCT range:        [{y_all.min():.0f}, {y_all.max():.0f}] ms")
    log.info(f"  Artifacts at:     {ARTIFACTS}")
    log.info(f"  Plots at:         {PLOTS}")


if __name__ == '__main__':
    main()
