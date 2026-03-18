"""Train HMM regime detector with 4 features and generate OOS predictions."""
import sys
sys.path.insert(0, "/Users/amandiwakar/.openclaw/workspace/btc-alpha")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from btc_alpha.data.feeds import fetch_btc_ohlcv
from btc_alpha.data.features import compute_features
from btc_alpha.regime.hmm import BTCRegimeDetector

# Load data
try:
    ohlcv = pd.read_parquet("data/btc_ohlcv.parquet")
    print(f"Loaded {len(ohlcv)} rows from parquet")
except FileNotFoundError:
    print("Fetching fresh data...")
    ohlcv = fetch_btc_ohlcv(start="2020-01-01")
    ohlcv.to_parquet("data/btc_ohlcv.parquet")

print(f"Date range: {ohlcv.index[0]} to {ohlcv.index[-1]}")

# ---- STEP 1: Feature comparison with OLD 3-feature model ----
print("\n" + "="*60)
print("STEP 1: Feature Comparison (downside_ratio vs signed_momentum)")
print("="*60)

# Compute features with asymmetry
features_3 = compute_features(ohlcv, include_asymmetry=False)
features_4 = compute_features(ohlcv, include_asymmetry=True)

# Train old 3-feature model to get regime labels for comparison
train_3 = features_3[features_3.index < "2024-01-01"]
detector_old = BTCRegimeDetector()
detector_old.train(train_3, use_4_features=False)
pred_3 = detector_old.predict(features_3)

# Compare feature distributions by regime
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

regime_colors = {"bull": "#2ecc71", "consolidation": "#f39c12", "bear": "#e74c3c"}

for idx, feat in enumerate(["downside_ratio", "signed_momentum"]):
    for col_idx, regime in enumerate(["bull", "consolidation", "bear"]):
        ax = axes[idx, col_idx]
        mask = pred_3["regime"] == regime
        vals = features_4.loc[pred_3.index[mask], feat].dropna()
        ax.hist(vals, bins=50, color=regime_colors[regime], alpha=0.7, density=True)
        ax.set_title(f"{feat} | {regime} (n={mask.sum()})")
        ax.axvline(vals.median(), color="black", linestyle="--", alpha=0.7)
        if idx == 0:
            ax.set_xlim(0, 1.2)

# Compute separation metric (difference of means / pooled std)
for feat in ["downside_ratio", "signed_momentum"]:
    vals = features_4[feat].dropna()
    regimes_aligned = pred_3.loc[vals.index, "regime"]
    bull_vals = vals[regimes_aligned == "bull"]
    bear_vals = vals[regimes_aligned == "bear"]
    consol_vals = vals[regimes_aligned == "consolidation"]
    
    pooled_std = vals.std()
    sep_bull_bear = abs(bull_vals.mean() - bear_vals.mean()) / (pooled_std + 1e-10)
    print(f"\n{feat}:")
    print(f"  Bull mean={bull_vals.mean():.4f}, Bear mean={bear_vals.mean():.4f}, Consol mean={consol_vals.mean():.4f}")
    print(f"  Bull-Bear separation (Cohen's d): {sep_bull_bear:.3f}")

plt.suptitle("Feature Distributions by Regime (3-feature HMM labels)", fontsize=14)
plt.tight_layout()
plt.savefig("outputs/btc_feature_comparison.png", dpi=150, bbox_inches="tight")
print(f"\nFeature comparison saved to outputs/btc_feature_comparison.png")

# ---- STEP 2: Train 4-feature model ----
print("\n" + "="*60)
print("STEP 2: Training 4-feature HMM (with downside_ratio)")
print("="*60)

train_4 = features_4[features_4.index < "2024-01-01"]
test_4 = features_4[features_4.index >= "2024-01-01"]
print(f"Train: {len(train_4)} rows ({train_4.index[0].date()} to {train_4.index[-1].date()})")
print(f"Test:  {len(test_4)} rows ({test_4.index[0].date()} to {test_4.index[-1].date()})")

detector = BTCRegimeDetector()
result = detector.train(train_4, use_4_features=True)

print(f"\nBest N states: {result['best_n_states']}")
print(f"BIC by state count:")
for n, bic in sorted(result['bic_results'].items()):
    marker = " <-- best" if n == result['best_n_states'] else ""
    print(f"  {n} states: {bic:.1f}{marker}")
print(f"State labels: {result['state_labels']}")

tm = np.array(result['transmat'])
labels = [result['state_labels'].get(i, f"s{i}") for i in range(len(tm))]
print(f"\nTransition matrix:")
print(f"  {'':>15} " + " ".join(f"{l:>12}" for l in labels))
for i, row in enumerate(tm):
    print(f"  {labels[i]:>15} " + " ".join(f"{v:>12.4f}" for v in row))

detector.save("models/btc_hmm_v2.pkl")
print(f"\nModel saved to models/btc_hmm_v2.pkl")

# ---- STEP 3: OOS predictions with filtering ----
print(f"\nGenerating OOS predictions (filtered)...")
full_pred = detector.predict_filtered(features_4)
oos_pred = full_pred[full_pred.index >= "2024-01-01"]

raw_transitions = (oos_pred["regime_raw"].values[1:] != oos_pred["regime_raw"].values[:-1]).sum()
filtered_transitions = (oos_pred["regime"].values[1:] != oos_pred["regime"].values[:-1]).sum()

print(f"\nOOS Regime Distribution (filtered):")
for regime in ["bull", "consolidation", "bear"]:
    count = (oos_pred["regime"] == regime).sum()
    pct = count / len(oos_pred) * 100
    print(f"  {regime:>15}: {count:>4} days ({pct:.1f}%)")

print(f"\nOOS Transitions: raw={raw_transitions}, filtered={filtered_transitions}")
print(f"Transition reduction: {(1 - filtered_transitions/max(raw_transitions,1))*100:.0f}%")

# ---- PLOTTING ----
fig, axes = plt.subplots(3, 1, figsize=(16, 14), gridspec_kw={"height_ratios": [3, 2, 1.5]})

ax = axes[0]
price = oos_pred["close"]
ax.plot(oos_pred.index, price, color="black", linewidth=1)
for regime, color in regime_colors.items():
    mask = oos_pred["regime"] == regime
    ax.fill_between(oos_pred.index, price.min() * 0.95, price.max() * 1.05,
                     where=mask, alpha=0.2, color=color, label=regime)
ax.set_title("BTC Price with Filtered HMM Regime (OOS: 2024–present)", fontsize=14)
ax.set_ylabel("Price (USD)")
ax.legend(loc="upper left")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

ax = axes[1]
for regime, color in regime_colors.items():
    col = f"prob_{regime}"
    if col in oos_pred.columns:
        ax.plot(oos_pred.index, oos_pred[col], color=color, label=regime, alpha=0.8)
ax.axhline(0.9, color="gray", linestyle="--", alpha=0.5, label="Transition threshold")
ax.set_title("Posterior Probabilities (OOS)")
ax.set_ylabel("Probability")
ax.legend(loc="upper right")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

ax = axes[2]
im = ax.imshow(tm, cmap="YlOrRd", vmin=0, vmax=1)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels)
for i in range(len(tm)):
    for j in range(len(tm)):
        ax.text(j, i, f"{tm[i][j]:.3f}", ha="center", va="center", fontsize=12)
ax.set_title("HMM Transition Matrix (4-feature)")
plt.colorbar(im, ax=ax)

plt.tight_layout()
plt.savefig("outputs/btc_hmm_training_v2.png", dpi=150, bbox_inches="tight")
print(f"\nPlot saved to outputs/btc_hmm_training_v2.png")
