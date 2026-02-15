# GCT Estimation v3 - Final Technical Report
**Generated**: 2026-02-15 11:47:16.598260
**Split**: 80/20 random at window level (seed=42)
**Train**: 1231 windows, shape (250, 4)
**Test**: 308 windows

## Results Summary

| Model | MAE (ms) | RMSE (ms) | R2 | MedAE (ms) |
|---|---|---|---|---|
| Linear Regression | 29.6 | 40.7 | 0.237 | 19.4 |
| Ridge | 29.3 | 40.4 | 0.246 | 19.3 |
| Random Forest | 27.3 | 40.5 | 0.243 | 14.2 |
| XGBoost (GBR) | 27.6 | 40.9 | 0.227 | 15.7 |
| 1D CNN | 27.0 | 38.0 | 0.335 | 18.0 |
| CNN+LSTM | 28.1 | 42.0 | 0.187 | 15.3 |

**Best model**: 1D CNN (MAE = 27.0 ms, R2 = 0.335)

## Error Buckets

| Model | <20ms | <50ms | <80ms |
|---|---|---|---|
| Linear Regression | 51.0% | 79.2% | 93.2% |
| Ridge | 50.6% | 79.5% | 93.5% |
| Random Forest | 56.5% | 80.2% | 92.9% |
| XGBoost (GBR) | 56.2% | 79.9% | 92.2% |
| 1D CNN | 54.5% | 81.5% | 92.9% |
| CNN+LSTM | 56.8% | 79.9% | 92.9% |

## Diagnostics

### What works
- 80/20 random split provides in-distribution test data
- Physics-based preprocessing (detrend + bandpass + event detection)
- No data leakage (normalization from train only)

### Best model residuals (1D CNN)
- Mean residual: -5.61 ms
- Std residual: 37.56 ms
- Median abs error: 18.05 ms

### Assessment: MODERATE
- R2 > 0 but < 0.5: models capture some variance but significant noise remains

### Potential issues
- Overfitting risk with random split (same-trial windows in train+test)
- GCT labels from accelerometer event detection (no gold-standard reference)
- Limited dataset size (3 subjects x 10 trials)
