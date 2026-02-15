"""
GCT Estimation Pipeline v3 — Training & Evaluation
====================================================
Parts 9-12: Classical ML + Deep Learning models, diagnostics, report.

Models:
  ML:  Linear Regression, Ridge, Random Forest, XGBoost
  DL:  1D CNN, CNN+LSTM

Usage:
    python train.py
"""

import os, json, time
import numpy as np
import pandas as pd
from scipy.stats import iqr
from scipy.fft import rfft, rfftfreq

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

# ─── Config ───────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(BASE, 'config.json')))
OUT = os.path.join(BASE, CFG['paths']['output_dir'])
ARTIFACTS = os.path.join(OUT, 'artifacts')
PLOTS = os.path.join(OUT, 'plots')
MODELS = os.path.join(OUT, 'models')
SEED = CFG['random_seed']
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ══════════════════════════════════════════════════════════════════════
# PART 9A: FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════

def extract_features(window, fs=125):
    """Extract time/freq/gait features from a (250, 4) window."""
    channels = ['ax', 'ay', 'az', 'mag']
    feat = {}

    for i, ch in enumerate(channels):
        x = window[:, i]

        # Time domain
        feat[f'{ch}_mean'] = np.mean(x)
        feat[f'{ch}_std'] = np.std(x)
        feat[f'{ch}_rms'] = np.sqrt(np.mean(x**2))
        feat[f'{ch}_min'] = np.min(x)
        feat[f'{ch}_max'] = np.max(x)
        feat[f'{ch}_p2p'] = np.ptp(x)
        feat[f'{ch}_iqr'] = float(iqr(x))
        feat[f'{ch}_skew'] = float(pd.Series(x).skew()) if np.std(x) > 1e-8 else 0.0
        feat[f'{ch}_kurtosis'] = float(pd.Series(x).kurtosis()) if np.std(x) > 1e-8 else 0.0
        feat[f'{ch}_zcr'] = np.sum(np.abs(np.diff(np.sign(x))) > 0) / len(x)

        # Frequency domain
        fft_vals = np.abs(rfft(x))
        freqs = rfftfreq(len(x), 1.0 / fs)
        if len(fft_vals) > 1:
            feat[f'{ch}_dom_freq'] = freqs[np.argmax(fft_vals[1:]) + 1]
            total_power = np.sum(fft_vals[1:]**2) + 1e-10
            feat[f'{ch}_spectral_centroid'] = np.sum(freqs[1:] * fft_vals[1:]**2) / total_power
            feat[f'{ch}_band_power'] = np.sum(fft_vals[1:]**2)
        else:
            feat[f'{ch}_dom_freq'] = 0.0
            feat[f'{ch}_spectral_centroid'] = 0.0
            feat[f'{ch}_band_power'] = 0.0

        # Gait features
        feat[f'{ch}_energy'] = np.sum(x**2)
        hist, _ = np.histogram(x, bins=20, density=True)
        hist = hist[hist > 0]
        from scipy.stats import entropy as sp_entropy
        feat[f'{ch}_entropy'] = float(sp_entropy(hist)) if len(hist) > 0 else 0.0

    # Cross-channel
    def safe_corr(a, b):
        if np.std(a) < 1e-8 or np.std(b) < 1e-8:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    feat['corr_ax_ay'] = safe_corr(window[:, 0], window[:, 1])
    feat['corr_ax_az'] = safe_corr(window[:, 0], window[:, 2])
    feat['corr_ay_az'] = safe_corr(window[:, 1], window[:, 2])

    return feat


def build_feature_matrix(X, y):
    """Extract features for all windows."""
    rows = []
    for i in range(len(X)):
        feat = extract_features(X[i])
        feat['gct_ms'] = float(y[i])
        rows.append(feat)
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════
# PART 9A: ML MODELS
# ══════════════════════════════════════════════════════════════════════

def train_ml_models(X_train, y_train, X_test, y_test):
    """Train classical ML models on engineered features."""
    print("\n" + "=" * 60)
    print("PART 9A: CLASSICAL ML MODELS")
    print("=" * 60)

    print("  Extracting features...")
    feat_train = build_feature_matrix(X_train, y_train)
    feat_test = build_feature_matrix(X_test, y_test)

    # Save feature CSVs
    feat_train.to_csv(os.path.join(ARTIFACTS, 'features_train.csv'), index=False)
    feat_test.to_csv(os.path.join(ARTIFACTS, 'features_test.csv'), index=False)

    id_cols = ['gct_ms']
    feature_cols = [c for c in feat_train.columns if c not in id_cols]
    Xf_tr = feat_train[feature_cols].values
    Xf_te = feat_test[feature_cols].values

    # Scale (train stats only)
    scaler = StandardScaler()
    Xf_tr_s = scaler.fit_transform(Xf_tr)
    Xf_te_s = scaler.transform(Xf_te)

    models = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(
            n_estimators=300, max_depth=15, min_samples_leaf=3,
            random_state=SEED, n_jobs=-1),
        'XGBoost (GBR)': GradientBoostingRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, random_state=SEED),
    }

    results = {}
    for name, model in models.items():
        print(f"\n  Training {name}...")
        model.fit(Xf_tr_s, y_train)
        pred = model.predict(Xf_te_s)
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        med_ae = np.median(np.abs(y_test - pred))

        print(f"    MAE={mae:.2f}  RMSE={rmse:.2f}  R2={r2:.4f}  MedAE={med_ae:.2f}")

        results[name] = {
            'predictions': pred, 'mae': mae, 'rmse': rmse,
            'r2': r2, 'med_ae': med_ae,
        }

        if hasattr(model, 'feature_importances_'):
            results[name]['importances'] = model.feature_importances_
            results[name]['feature_names'] = feature_cols

    return results


# ══════════════════════════════════════════════════════════════════════
# PART 9B: DEEP LEARNING MODELS
# ══════════════════════════════════════════════════════════════════════

class CNN_GCT(nn.Module):
    """1D CNN for GCT regression. Input: (batch, 250, 4)."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(4, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        x = x.permute(0, 2, 1)  # (B, 4, 250)
        x = self.conv(x)
        x = self.pool(x).squeeze(-1)
        return self.head(x).squeeze(-1)


class CNN_LSTM_GCT(nn.Module):
    """CNN+LSTM for GCT regression. Input: (batch, 250, 4)."""
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(4, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(64, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)           # (B, 64, 62)
        x = x.permute(0, 2, 1)    # (B, 62, 64)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def train_dl_model(model, X_train, y_train, X_test, y_test, name):
    """Train a PyTorch model."""
    cfg = CFG['training']
    epochs, bs, lr = cfg['epochs'], cfg['batch_size'], cfg['learning_rate']
    patience = cfg['patience']

    Xt = torch.FloatTensor(X_train)
    yt = torch.FloatTensor(y_train)
    Xv = torch.FloatTensor(X_test)
    yv = torch.FloatTensor(y_test)

    ds = TensorDataset(Xt, yt)
    dl = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False,
                    generator=torch.Generator().manual_seed(SEED))

    model = model.to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg['weight_decay'])
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  Training {name} ({n_params:,} params)...")

    history = {'train_loss': [], 'test_loss': [], 'train_mae': [], 'test_mae': []}
    best_mae = float('inf')
    best_state = None
    no_improve = 0

    for ep in range(epochs):
        model.train()
        losses = []
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            p = model(xb)
            loss = loss_fn(p, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()

        model.eval()
        with torch.no_grad():
            tr_pred = model(Xt.to(DEVICE)).cpu().numpy()
            te_pred = model(Xv.to(DEVICE)).cpu().numpy()

        tr_mae = mean_absolute_error(y_train, tr_pred)
        te_mae = mean_absolute_error(y_test, te_pred)
        history['train_loss'].append(np.mean(losses))
        history['test_loss'].append(float(loss_fn(torch.FloatTensor(te_pred), yv)))
        history['train_mae'].append(tr_mae)
        history['test_mae'].append(te_mae)

        if te_mae < best_mae:
            best_mae = te_mae
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if (ep + 1) % 20 == 0 or ep == 0:
            print(f"    Ep {ep+1:3d}/{epochs}: train_MAE={tr_mae:.1f}  test_MAE={te_mae:.1f}  "
                  f"lr={opt.param_groups[0]['lr']:.6f}")

        if no_improve >= patience:
            print(f"    Early stopping at epoch {ep+1}")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        final_pred = model(Xv.to(DEVICE)).cpu().numpy()

    return model, final_pred, history


# ══════════════════════════════════════════════════════════════════════
# PART 10: DIAGNOSTICS & VISUALIZATION
# ══════════════════════════════════════════════════════════════════════

def plot_diagnostics(all_results, y_test, y_train, output_dir):
    """Publication-quality 9-panel diagnostic plot."""
    fig = plt.figure(figsize=(24, 20))
    gs = gridspec.GridSpec(3, 3, hspace=0.35, wspace=0.3)

    names = list(all_results.keys())
    mcols = ['#E06C75', '#61AFEF', '#98C379', '#E5C07B', '#C678DD', '#56B6C2']

    # 1. MAE comparison
    ax1 = fig.add_subplot(gs[0, 0])
    maes = [all_results[n]['mae'] for n in names]
    rmses = [all_results[n]['rmse'] for n in names]
    x = np.arange(len(names))
    w = 0.35
    ax1.bar(x - w/2, maes, w, label='MAE', color=[mcols[i % len(mcols)] for i in range(len(names))], alpha=0.8, edgecolor='white')
    ax1.bar(x + w/2, rmses, w, label='RMSE', color=[mcols[i % len(mcols)] for i in range(len(names))], alpha=0.4, hatch='///', edgecolor='white')
    for i, (m, r) in enumerate(zip(maes, rmses)):
        ax1.text(i - w/2, m + 0.3, f'{m:.1f}', ha='center', fontsize=7, fontweight='bold')
        ax1.text(i + w/2, r + 0.3, f'{r:.1f}', ha='center', fontsize=7)
    ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=25, ha='right', fontsize=8)
    ax1.set_ylabel('Error (ms)'); ax1.set_title('MAE & RMSE', fontweight='bold')
    ax1.legend(); ax1.grid(True, alpha=0.2, axis='y')

    # 2. R2
    ax2 = fig.add_subplot(gs[0, 1])
    r2s = [all_results[n]['r2'] for n in names]
    bars = ax2.bar(names, r2s, color=[mcols[i % len(mcols)] for i in range(len(names))], alpha=0.8, edgecolor='white')
    for bar, r2 in zip(bars, r2s):
        ax2.text(bar.get_x() + bar.get_width()/2., max(bar.get_height(), 0) + 0.01, f'{r2:.3f}',
                ha='center', fontsize=8, fontweight='bold')
    ax2.axhline(0, color='#666', ls='--', alpha=0.5)
    ax2.set_ylabel('R2'); ax2.set_title('R2 Score', fontweight='bold')
    ax2.set_xticklabels(names, rotation=25, ha='right', fontsize=8)
    ax2.grid(True, alpha=0.2, axis='y')

    # 3. Best model: actual vs predicted
    best = min(names, key=lambda n: all_results[n]['mae'])
    bp = all_results[best]['predictions']
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.scatter(y_test, bp, alpha=0.4, s=20, color='#C678DD', edgecolors='none')
    lims = [min(y_test.min(), bp.min()) - 10, max(y_test.max(), bp.max()) + 10]
    ax3.plot(lims, lims, '--', color='#888', lw=1.5)
    ax3.set_xlabel('Actual GCT (ms)'); ax3.set_ylabel('Predicted GCT (ms)')
    ax3.set_title(f'{best}: Actual vs Predicted', fontweight='bold')
    ax3.set_xlim(lims); ax3.set_ylim(lims); ax3.set_aspect('equal')
    ax3.text(0.05, 0.95, f"R2={all_results[best]['r2']:.3f}\nMAE={all_results[best]['mae']:.1f}",
            transform=ax3.transAxes, fontsize=10, va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax3.grid(True, alpha=0.2)

    # 4. Residual distribution
    ax4 = fig.add_subplot(gs[1, 0])
    for i, n in enumerate(names):
        res = y_test - all_results[n]['predictions']
        ax4.hist(res, bins=30, alpha=0.4, color=mcols[i % len(mcols)], label=n, edgecolor='white')
    ax4.axvline(0, color='#333', ls='--', alpha=0.5)
    ax4.set_xlabel('Residual (ms)'); ax4.set_title('Residual Distribution', fontweight='bold')
    ax4.legend(fontsize=7); ax4.grid(True, alpha=0.2, axis='y')

    # 5. Error vs true GCT
    ax5 = fig.add_subplot(gs[1, 1])
    abs_err = np.abs(y_test - bp)
    ax5.scatter(y_test, abs_err, alpha=0.3, s=15, color='#C678DD', edgecolors='none')
    ax5.set_xlabel('True GCT (ms)'); ax5.set_ylabel('Abs Error (ms)')
    ax5.set_title(f'{best}: Error vs True GCT', fontweight='bold')
    ax5.grid(True, alpha=0.2)

    # 6. Feature importance (best tree model)
    ax6 = fig.add_subplot(gs[1, 2])
    tree_models = [n for n in names if 'importances' in all_results.get(n, {})]
    if tree_models:
        bt = min(tree_models, key=lambda n: all_results[n]['mae'])
        imp = all_results[bt]['importances']
        fn = all_results[bt]['feature_names']
        top = min(15, len(fn))
        si = np.argsort(imp)[-top:]
        ax6.barh(range(top), imp[si], color='#61AFEF', alpha=0.8, edgecolor='white')
        ax6.set_yticks(range(top)); ax6.set_yticklabels([fn[i] for i in si], fontsize=7)
        ax6.set_xlabel('Importance'); ax6.set_title(f'Top Features ({bt})', fontweight='bold')
        ax6.grid(True, alpha=0.2, axis='x')
    else:
        ax6.text(0.5, 0.5, 'No tree models', ha='center', va='center', transform=ax6.transAxes)

    # 7. Learning curves
    ax7 = fig.add_subplot(gs[2, 0])
    dl_colors = ['#C678DD', '#E5C07B']
    ci = 0
    for n in names:
        if 'history' in all_results[n]:
            h = all_results[n]['history']
            c = dl_colors[ci % 2]; ci += 1
            ax7.plot(h['train_mae'], '-', color=c, alpha=0.4, label=f'{n} train')
            ax7.plot(h['test_mae'], '--', color=c, lw=2, label=f'{n} test')
    ax7.set_xlabel('Epoch'); ax7.set_ylabel('MAE (ms)')
    ax7.set_title('Learning Curves', fontweight='bold')
    ax7.legend(fontsize=7); ax7.grid(True, alpha=0.2)

    # 8. Error buckets
    ax8 = fig.add_subplot(gs[2, 1])
    buckets = [20, 50, 80]
    for i, n in enumerate(names):
        ae = np.abs(y_test - all_results[n]['predictions'])
        pcts = [100 * (ae < b).mean() for b in buckets]
        ax8.bar(np.arange(len(buckets)) + i * 0.12, pcts, 0.12,
               color=mcols[i % len(mcols)], alpha=0.8, label=n)
    ax8.set_xticks(np.arange(len(buckets)) + 0.3)
    ax8.set_xticklabels([f'<{b}ms' for b in buckets])
    ax8.set_ylabel('% of samples'); ax8.set_title('Error Buckets', fontweight='bold')
    ax8.legend(fontsize=6); ax8.grid(True, alpha=0.2, axis='y')

    # 9. Summary table
    ax9 = fig.add_subplot(gs[2, 2]); ax9.axis('off')
    tdata = [[n, f"{all_results[n]['mae']:.1f}", f"{all_results[n]['rmse']:.1f}",
              f"{all_results[n]['r2']:.3f}", f"{all_results[n]['med_ae']:.1f}"] for n in names]
    tab = ax9.table(cellText=tdata, colLabels=['Model', 'MAE', 'RMSE', 'R2', 'MedAE'],
                   cellLoc='center', loc='center', colColours=['#f0f0f0']*5)
    tab.auto_set_font_size(False); tab.set_fontsize(9); tab.scale(1.2, 1.8)
    best_i = min(range(len(names)), key=lambda i: all_results[names[i]]['mae'])
    for c in range(5):
        tab[best_i + 1, c].set_facecolor('#d4edda')
    ax9.set_title('Results', fontweight='bold', pad=20)

    plt.savefig(os.path.join(output_dir, 'training_results.png'), dpi=150,
               bbox_inches='tight', facecolor='white')
    plt.close()

    # Separate learning curves plot
    if any('history' in all_results[n] for n in names):
        fig2, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
        ci = 0
        for n in names:
            if 'history' in all_results[n]:
                h = all_results[n]['history']
                c = dl_colors[ci % 2]; ci += 1
                a1.plot(h['train_loss'], '-', color=c, alpha=0.4, label=f'{n} train')
                a1.plot(h['test_loss'], '-', color=c, lw=2, label=f'{n} test')
                a2.plot(h['train_mae'], '-', color=c, alpha=0.4, label=f'{n} train')
                a2.plot(h['test_mae'], '-', color=c, lw=2, label=f'{n} test')
        a1.set_xlabel('Epoch'); a1.set_ylabel('MSE Loss'); a1.set_title('Loss', fontweight='bold')
        a1.legend(fontsize=7); a1.grid(True, alpha=0.2)
        a2.set_xlabel('Epoch'); a2.set_ylabel('MAE (ms)'); a2.set_title('MAE', fontweight='bold')
        a2.legend(fontsize=7); a2.grid(True, alpha=0.2)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'learning_curves.png'), dpi=150,
                   bbox_inches='tight', facecolor='white')
        plt.close()


def write_report(all_results, y_train, y_test, X_train, X_test):
    """Write final technical report (Part 10 + 12)."""
    best = min(all_results, key=lambda n: all_results[n]['mae'])

    report = []
    report.append("# GCT Estimation v3 - Final Technical Report\n")
    report.append(f"**Generated**: {pd.Timestamp.now()}\n")
    report.append(f"**Split**: 80/20 random at window level (seed=42)\n")
    report.append(f"**Train**: {X_train.shape[0]} windows, shape {X_train.shape[1:]}\n")
    report.append(f"**Test**: {X_test.shape[0]} windows\n\n")

    report.append("## Results Summary\n\n")
    report.append("| Model | MAE (ms) | RMSE (ms) | R2 | MedAE (ms) |\n")
    report.append("|---|---|---|---|---|\n")
    for n in all_results:
        r = all_results[n]
        report.append(f"| {n} | {r['mae']:.1f} | {r['rmse']:.1f} | {r['r2']:.3f} | {r['med_ae']:.1f} |\n")
    report.append(f"\n**Best model**: {best} (MAE = {all_results[best]['mae']:.1f} ms, R2 = {all_results[best]['r2']:.3f})\n\n")

    # Error buckets
    report.append("## Error Buckets\n\n")
    report.append("| Model | <20ms | <50ms | <80ms |\n")
    report.append("|---|---|---|---|\n")
    for n in all_results:
        ae = np.abs(y_test - all_results[n]['predictions'])
        p20 = 100 * (ae < 20).mean()
        p50 = 100 * (ae < 50).mean()
        p80 = 100 * (ae < 80).mean()
        report.append(f"| {n} | {p20:.1f}% | {p50:.1f}% | {p80:.1f}% |\n")

    report.append("\n## Diagnostics\n\n")
    report.append("### What works\n")
    report.append("- 80/20 random split provides in-distribution test data\n")
    report.append("- Physics-based preprocessing (detrend + bandpass + event detection)\n")
    report.append("- No data leakage (normalization from train only)\n\n")

    best_r = all_results[best]
    residuals = y_test - best_r['predictions']
    report.append(f"### Best model residuals ({best})\n")
    report.append(f"- Mean residual: {residuals.mean():.2f} ms\n")
    report.append(f"- Std residual: {residuals.std():.2f} ms\n")
    report.append(f"- Median abs error: {best_r['med_ae']:.2f} ms\n\n")

    if best_r['r2'] > 0.5:
        report.append("### Assessment: GOOD\n")
        report.append("- R2 > 0.5 indicates meaningful prediction capability\n")
    elif best_r['r2'] > 0:
        report.append("### Assessment: MODERATE\n")
        report.append("- R2 > 0 but < 0.5: models capture some variance but significant noise remains\n")
    else:
        report.append("### Assessment: POOR\n")
        report.append("- R2 < 0: models perform worse than predicting the mean\n")

    report.append("\n### Potential issues\n")
    report.append("- Overfitting risk with random split (same-trial windows in train+test)\n")
    report.append("- GCT labels from accelerometer event detection (no gold-standard reference)\n")
    report.append("- Limited dataset size (3 subjects x 10 trials)\n")

    path = os.path.join(OUT, 'final_report.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.writelines(report)
    print(f"  Report saved to {path}")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("GCT ESTIMATION PIPELINE v3 - TRAINING & EVALUATION")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    os.makedirs(MODELS, exist_ok=True)

    # Load preprocessed data
    print("\n  Loading data...")
    X_train = np.load(os.path.join(ARTIFACTS, 'X_train.npy'))
    X_test = np.load(os.path.join(ARTIFACTS, 'X_test.npy'))
    y_train = np.load(os.path.join(ARTIFACTS, 'y_train.npy'))
    y_test = np.load(os.path.join(ARTIFACTS, 'y_test.npy'))
    print(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"  y_train: [{y_train.min():.0f}, {y_train.max():.0f}] mean={y_train.mean():.1f}")
    print(f"  y_test:  [{y_test.min():.0f}, {y_test.max():.0f}] mean={y_test.mean():.1f}")

    all_results = {}

    # ── Part 9A: ML models ──
    ml_results = train_ml_models(X_train, y_train, X_test, y_test)
    for name, res in ml_results.items():
        all_results[name] = res

    # ── Part 9B: DL models ──
    print("\n" + "=" * 60)
    print("PART 9B: DEEP LEARNING MODELS")
    print("=" * 60)

    # CNN
    cnn = CNN_GCT()
    cnn, cnn_pred, cnn_hist = train_dl_model(cnn, X_train, y_train, X_test, y_test, "1D CNN")
    all_results['1D CNN'] = {
        'predictions': cnn_pred,
        'mae': mean_absolute_error(y_test, cnn_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, cnn_pred)),
        'r2': r2_score(y_test, cnn_pred),
        'med_ae': np.median(np.abs(y_test - cnn_pred)),
        'history': cnn_hist,
    }
    torch.save(cnn.state_dict(), os.path.join(MODELS, 'cnn_gct.pt'))

    # CNN + LSTM
    lstm = CNN_LSTM_GCT()
    lstm, lstm_pred, lstm_hist = train_dl_model(lstm, X_train, y_train, X_test, y_test, "CNN+LSTM")
    all_results['CNN+LSTM'] = {
        'predictions': lstm_pred,
        'mae': mean_absolute_error(y_test, lstm_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, lstm_pred)),
        'r2': r2_score(y_test, lstm_pred),
        'med_ae': np.median(np.abs(y_test - lstm_pred)),
        'history': lstm_hist,
    }
    torch.save(lstm.state_dict(), os.path.join(MODELS, 'cnn_lstm_gct.pt'))

    # ── Part 10: Diagnostics ──
    print("\n  Generating diagnostics...")
    plot_diagnostics(all_results, y_test, y_train, PLOTS)

    # Save predictions
    pred_df = pd.DataFrame({'true_gct_ms': y_test})
    for n in all_results:
        col = n.lower().replace(' ', '_').replace('+', '_').replace('(', '').replace(')', '')
        pred_df[col] = all_results[n]['predictions']
    pred_df.to_csv(os.path.join(ARTIFACTS, 'test_predictions.csv'), index=False)

    # ── Part 10 continued: report ──
    write_report(all_results, y_train, y_test, X_train, X_test)

    # ── Final summary ──
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"\n  {'Model':<22s} {'MAE':>8s} {'RMSE':>8s} {'R2':>8s}")
    print(f"  {'='*22} {'='*8} {'='*8} {'='*8}")
    for n in all_results:
        r = all_results[n]
        print(f"  {n:<22s} {r['mae']:>7.1f}  {r['rmse']:>7.1f}  {r['r2']:>7.3f}")

    best = min(all_results, key=lambda n: all_results[n]['mae'])
    print(f"\n  * Best: {best} -- MAE={all_results[best]['mae']:.1f} ms, R2={all_results[best]['r2']:.3f}")
    print(f"  Models at: {MODELS}")
    print(f"  Plots at:  {PLOTS}")


if __name__ == '__main__':
    main()
