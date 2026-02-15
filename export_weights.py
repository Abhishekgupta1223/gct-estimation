"""
Export trained PyTorch 1D CNN weights to JSON for pure-Kotlin inference.
Fuses BatchNorm into Conv1d for efficiency.
Validates numpy-only inference matches PyTorch.

Usage:
    python export_weights.py
"""
import os, json, sys
import numpy as np
import torch
import torch.nn as nn

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, 'output_v3')
MODELS = os.path.join(OUT, 'models')
DEPLOY = os.path.join(OUT, 'deploy')
ASSETS = os.path.join(BASE, 'android-app', 'app', 'src', 'main', 'assets')
os.makedirs(DEPLOY, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────
# 1. Rebuild CNN architecture (must match train.py exactly)
# ─────────────────────────────────────────────────────────────────────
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


# ─────────────────────────────────────────────────────────────────────
# 2. Load trained weights
# ─────────────────────────────────────────────────────────────────────
print("Loading PyTorch model...")
model = CNN_GCT()
state = torch.load(os.path.join(MODELS, 'cnn_gct.pt'), map_location='cpu', weights_only=True)
model.load_state_dict(state)
model.eval()
print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")


# ─────────────────────────────────────────────────────────────────────
# 3. Fuse BatchNorm into Conv1d
# ─────────────────────────────────────────────────────────────────────
def fuse_conv_bn(conv, bn):
    """Fuse Conv1d + BatchNorm1d into a single Conv1d (weight + bias)."""
    # BN params
    gamma = bn.weight.data        # scale
    beta = bn.bias.data           # shift
    mu = bn.running_mean.data
    var = bn.running_var.data
    eps = bn.eps
    
    # Fused scale factor per output channel
    scale = gamma / torch.sqrt(var + eps)
    
    # Fused weight: W_fused[c] = W[c] * scale[c]
    w_fused = conv.weight.data * scale.view(-1, 1, 1)
    
    # Fused bias: b_fused[c] = (b[c] - mu[c]) * scale[c] + beta[c]
    if conv.bias is not None:
        b_fused = (conv.bias.data - mu) * scale + beta
    else:
        b_fused = -mu * scale + beta
    
    return w_fused.numpy(), b_fused.numpy()


print("\nFusing BatchNorm into Conv layers...")

# Block 1: conv.0 (Conv1d) + conv.1 (BN)
w1, b1 = fuse_conv_bn(model.conv[0], model.conv[1])
print(f"  Block 1: Conv1d(4→32, k=7, pad=3) → fused weight {w1.shape}, bias {b1.shape}")

# Block 2: conv.4 (Conv1d) + conv.5 (BN)
w2, b2 = fuse_conv_bn(model.conv[4], model.conv[5])
print(f"  Block 2: Conv1d(32→64, k=5, pad=2) → fused weight {w2.shape}, bias {b2.shape}")

# Block 3: conv.8 (Conv1d) + conv.9 (BN)
w3, b3 = fuse_conv_bn(model.conv[8], model.conv[9])
print(f"  Block 3: Conv1d(64→128, k=3, pad=1) → fused weight {w3.shape}, bias {b3.shape}")

# FC layers
fc1_w = model.head[0].weight.data.numpy()  # (64, 128)
fc1_b = model.head[0].bias.data.numpy()    # (64,)
fc2_w = model.head[3].weight.data.numpy()  # (1, 64)
fc2_b = model.head[3].bias.data.numpy()    # (1,)

print(f"  FC1: Linear(128→64) → weight {fc1_w.shape}, bias {fc1_b.shape}")
print(f"  FC2: Linear(64→1) → weight {fc2_w.shape}, bias {fc2_b.shape}")


# ─────────────────────────────────────────────────────────────────────
# 4. Validate: numpy-only forward pass
# ─────────────────────────────────────────────────────────────────────
def conv1d_np(x, w, b, padding):
    """1D convolution. x: (C_in, L), w: (C_out, C_in, K), b: (C_out,)"""
    c_out, c_in, k = w.shape
    L = x.shape[1]
    
    # Pad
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


def relu_np(x):
    return np.maximum(x, 0)


def maxpool1d_np(x, kernel=2):
    """Max pool with kernel size 2, stride 2."""
    c, L = x.shape
    L_out = L // kernel
    y = np.zeros((c, L_out), dtype=np.float32)
    for i in range(L_out):
        y[:, i] = x[:, i*kernel:(i+1)*kernel].max(axis=1)
    return y


def adaptive_avg_pool_np(x):
    """Global average pool → (C, 1)."""
    return x.mean(axis=1)


def linear_np(x, w, b):
    """Linear layer. x: (in,), w: (out, in), b: (out,)"""
    return w @ x + b


def forward_numpy(inp, weights):
    """Full forward pass using only numpy. inp: (250, 4)"""
    # Permute to (4, 250) — channels first
    x = inp.T.astype(np.float32)
    
    # Block 1
    x = conv1d_np(x, weights['conv1_w'], weights['conv1_b'], padding=3)
    x = relu_np(x)
    x = maxpool1d_np(x)
    
    # Block 2
    x = conv1d_np(x, weights['conv2_w'], weights['conv2_b'], padding=2)
    x = relu_np(x)
    x = maxpool1d_np(x)
    
    # Block 3
    x = conv1d_np(x, weights['conv3_w'], weights['conv3_b'], padding=1)
    x = relu_np(x)
    x = maxpool1d_np(x)
    
    # Global avg pool
    x = adaptive_avg_pool_np(x)  # (128,)
    
    # FC1 + ReLU
    x = relu_np(linear_np(x, weights['fc1_w'], weights['fc1_b']))
    
    # FC2
    x = linear_np(x, weights['fc2_w'], weights['fc2_b'])
    
    return x[0]  # scalar


weights = {
    'conv1_w': w1, 'conv1_b': b1,
    'conv2_w': w2, 'conv2_b': b2,
    'conv3_w': w3, 'conv3_b': b3,
    'fc1_w': fc1_w, 'fc1_b': fc1_b,
    'fc2_w': fc2_w, 'fc2_b': fc2_b,
}

print("\nValidating numpy inference vs PyTorch...")
max_diff = 0
for i in range(5):
    np.random.seed(42 + i)
    test_input = np.random.randn(250, 4).astype(np.float32)
    
    # PyTorch reference
    with torch.no_grad():
        pt_out = model(torch.from_numpy(test_input).unsqueeze(0)).item()
    
    # Numpy inference
    np_out = forward_numpy(test_input, weights)
    
    diff = abs(pt_out - np_out)
    max_diff = max(max_diff, diff)
    print(f"  Test {i}: PyTorch={pt_out:.4f}ms, NumPy={np_out:.4f}ms, diff={diff:.6f}")

print(f"\n  Max difference: {max_diff:.6f}")
if max_diff < 0.01:
    print("  ✓ PASS: Numpy inference matches PyTorch")
else:
    print("  ✗ FAIL: Difference too large!")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────
# 5. Export to JSON
# ─────────────────────────────────────────────────────────────────────
print("\nExporting weights to JSON...")

model_json = {
    "architecture": "CNN_GCT_fused",
    "description": "1D CNN with BN folded into Conv. Pure inference, no BN at runtime.",
    "total_params": int(sum(v.size for v in weights.values())),
    "layers": [
        {
            "name": "conv1",
            "type": "conv1d",
            "in_channels": 4, "out_channels": 32,
            "kernel_size": 7, "padding": 3,
            "activation": "relu", "pool": "maxpool2",
            "weight": w1.flatten().tolist(),
            "bias": b1.tolist()
        },
        {
            "name": "conv2",
            "type": "conv1d",
            "in_channels": 32, "out_channels": 64,
            "kernel_size": 5, "padding": 2,
            "activation": "relu", "pool": "maxpool2",
            "weight": w2.flatten().tolist(),
            "bias": b2.tolist()
        },
        {
            "name": "conv3",
            "type": "conv1d",
            "in_channels": 64, "out_channels": 128,
            "kernel_size": 3, "padding": 1,
            "activation": "relu", "pool": "maxpool2",
            "weight": w3.flatten().tolist(),
            "bias": b3.tolist()
        },
        {
            "name": "global_avg_pool",
            "type": "adaptive_avg_pool1d"
        },
        {
            "name": "fc1",
            "type": "linear",
            "in_features": 128, "out_features": 64,
            "activation": "relu",
            "weight": fc1_w.flatten().tolist(),
            "bias": fc1_b.tolist()
        },
        {
            "name": "fc2",
            "type": "linear",
            "in_features": 64, "out_features": 1,
            "activation": "none",
            "weight": fc2_w.flatten().tolist(),
            "bias": fc2_b.tolist()
        }
    ]
}

# Save to deploy dir
json_path = os.path.join(DEPLOY, 'model_weights.json')
with open(json_path, 'w') as f:
    json.dump(model_json, f)
print(f"  Saved: {json_path} ({os.path.getsize(json_path):,} bytes)")

# Copy to Android assets
assets_path = os.path.join(ASSETS, 'model_weights.json')
with open(assets_path, 'w') as f:
    json.dump(model_json, f)
print(f"  Copied: {assets_path}")

print("\n✓ Export complete!")
