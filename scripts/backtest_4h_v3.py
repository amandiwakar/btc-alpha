#!/usr/bin/env python3
"""
BTC-Alpha 4H Backtest v3 — recalibrated CB + v3 features.

CB: lookback=30, sigma=4.3 (54 triggers, hits all 4 crashes)
Features: v3 preset (42-bar vol, 60-bar trend/volume/momentum)
HMM: 3-state, 4 features, train 2021-2023, OOS 2024+

Usage:
    .venv/bin/python3 scripts/backtest_4h_v3.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from btc_alpha.data.features import compute_features
from btc_alpha.regime.hmm import BTCRegimeDetector
from btc_alpha.regime.circuit_breaker import VolCircuitBreaker
from btc_alpha.regime.position_sizer import PositionSizer

# ── Load data ────────────────────────────────────────────────────────────

print("Loading data...")
ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]
print(f"  4H bars: {len(ohlcv_4h)} ({ohlcv_4h.index[0]} to {ohlcv_4h.index[-1]})")

TRAIN_END = "2023-12-31"

# ── Compute v3 features ──────────────────────────────────────────────────

print("\nComputing v3 features...")
features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
print(f"  Features: {len(features)} bars, windows: {features.attrs.get('window_config', {})}")

# Re-standardize using training period stats only
train_feat = features[features.index <= TRAIN_END]
test_feat = features[features.index > TRAIN_END]
print(f"  Train: {len(train_feat)} bars, Test: {len(test_feat)} bars")

feat_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
train_means = train_feat[feat_cols].mean()
train_stds = train_feat[feat_cols].std()
for col in feat_cols:
    features[f"{col}_z"] = (features[col] - train_means[col]) / train_stds[col]
features.attrs["scaler_means"] = train_means.to_dict()
features.attrs["scaler_stds"] = train_stds.to_dict()

# ── Train HMM ────────────────────────────────────────────────────────────

print("\nTraining HMM on training data...")
detector = BTCRegimeDetector()
train_result = detector.train(
    features[features.index <= TRAIN_END],
    n_states=3, use_4_features=True, force_n_states=True,
)
print(f"  States: {train_result['state_labels']}")
print(f"  Transition matrix:")
for i, row in enumerate(train_result['transmat']):
    label = train_result['state_labels'].get(i, f'state_{i}')
    print(f"    {label}: {[f'{v:.3f}' for v in row]}")

detector.save(ROOT / "models" / "btc_hmm_4h_v3.pkl")

# ── Filtered predictions ─────────────────────────────────────────────────

print("\nRunning filtered regime predictions...")
pred = detector.predict_filtered(
    features,
    risk_on_threshold=0.95,
    risk_on_bars=3,
    risk_off_threshold=0.70,
    risk_off_bars=1,
    neutral_threshold=0.85,
    neutral_bars=2,
    min_hold_bars=18,
    crash_threshold=0.95,
)
pred["high"] = ohlcv_4h.loc[pred.index, "high"]
pred["low"] = ohlcv_4h.loc[pred.index, "low"]

# Regime diagnostics
raw_trans = (pred["regime_raw"].values[1:] != pred["regime_raw"].values[:-1]).sum()
filt_trans = (pred["regime"].values[1:] != pred["regime"].values[:-1]).sum()
print(f"  Raw transitions: {raw_trans}, Filtered: {filt_trans}")

print("\nRegime distribution (full period):")
for r in ["bull", "consolidation", "bear"]:
    print(f"  {r}: {(pred['regime'] == r).mean():.1%}")

# 2022 bear check
bear_2022 = pred["2022-05-01":"2022-12-31"]
if len(bear_2022) > 0:
    print("\n2022 Bear Market (May-Dec):")
    for r in ["bull", "consolidation", "bear"]:
        print(f"  {r}: {(bear_2022['regime'] == r).mean():.1%}")
    bull_flips = ((bear_2022["regime"] == "bull") & (bear_2022["regime"].shift(1) != "bull")).sum()
    print(f"  Bull flips: {bull_flips}")

# 2024-2025 check
period_2024 = pred["2024-01-01":"2025-12-31"]
if len(period_2024) > 0:
    print("\n2024-2025 Period:")
    for r in ["bull", "consolidation", "bear"]:
        pct = (period_2024["regime"] == r).mean()
        print(f"  {r}: {pct:.1%}")
    bear_pct = (period_2024["regime"] == "bear").mean()
    print(f"  Bear < 20% target → {'✅' if bear_pct < 0.20 else '❌'}")

# ── Backtest with recalibrated CB ────────────────────────────────────────

print("\nRunning backtest (CB: lookback=30, sigma=4.3)...")

# Custom backtest with recalibrated CB
from btc_alpha.backtest.engine import BTCBacktester

# Recalibrated CB: lookback=30, sigma=4.3 (54 triggers, 4/4 crashes)
bt = BTCBacktester(funding_cost_daily=0.0001, cb_sigma=4.3, cb_lookback=180, cb_parkinson_lookback=30)

result = bt.run(
    pred,
    use_circuit_breaker=True,
    use_portfolio_stoploss=True,
    stoploss_dd_threshold=-0.30,
    stoploss_cooldown_days=30,
)

df_bt = result["df"]
metrics = result["metrics"]
s = metrics["strategy"]
b = metrics["buy_hold"]

# ── Results ──────────────────────────────────────────────────────────────

print(f"\n{'='*70}")
print("FULL PERIOD METRICS")
print(f"{'='*70}")
print(f"  {'Metric':<25} {'Strategy':>15} {'Buy & Hold':>15}")
print(f"  {'-'*55}")
for key in ["total_return", "cagr", "max_drawdown", "sharpe", "sortino", "annual_vol"]:
    sv, bv = s[key], b[key]
    if key in ["total_return", "cagr", "max_drawdown", "annual_vol"]:
        print(f"  {key:<25} {sv:>14.1%} {bv:>14.1%}")
    else:
        print(f"  {key:<25} {sv:>15.3f} {bv:>15.3f}")

print(f"\n  CB triggers: {metrics['cb_triggers']}")
print(f"  Stop-loss triggers: {metrics['stoploss_triggers']}")
print(f"  Regime transitions: {metrics['regime_transitions']}")

# OOS
oos = df_bt[df_bt.index > TRAIN_END]
if len(oos) > 0:
    oos_ret = oos["strat_return"].values
    oos_eq = oos["strat_equity"].values
    oos_dd = oos["strat_drawdown"].values
    oos_total = oos_eq[-1] / oos_eq[0] - 1
    oos_vol = np.std(oos_ret) * np.sqrt(365 * 6)
    oos_sharpe = (np.mean(oos_ret) * 365 * 6) / (oos_vol + 1e-10)
    oos_mdd = oos_dd.min()
    print(f"\n  OOS ({TRAIN_END}+): return={oos_total:.1%}, MDD={oos_mdd:.1%}, Sharpe={oos_sharpe:.3f}")

# Crash analysis
crash_periods = {
    "May 2021 Crash": ("2021-05-01", "2021-06-01"),
    "Luna/3AC": ("2022-05-01", "2022-07-15"),
    "FTX": ("2022-11-01", "2022-12-15"),
    "Aug 2024": ("2024-08-01", "2024-08-15"),
}
print(f"\nCrash Period Analysis:")
for name, (start, end) in crash_periods.items():
    mask = (df_bt.index >= start) & (df_bt.index <= end)
    if mask.sum() == 0:
        continue
    period = df_bt[mask]
    triggers = int(period["cb_trigger"].sum())
    avg_lev = period["leverage"].mean()
    bh_ret = (period["bh_equity"].iloc[-1] / period["bh_equity"].iloc[0]) - 1
    strat_ret = (period["strat_equity"].iloc[-1] / period["strat_equity"].iloc[0]) - 1
    print(f"  {name:>20}: CB={triggers}, avg_lev={avg_lev:.2f}, BTC={bh_ret:.1%}, strat={strat_ret:.1%}")

# Scorecard
mdd = abs(s["max_drawdown"])
sharpe = s["sharpe"]
bear_2024 = (period_2024["regime"] == "bear").mean() if len(period_2024) > 0 else 1.0
print(f"\n{'='*70}")
print("SCORECARD")
print(f"{'='*70}")
print(f"  Max Drawdown:     {-mdd:.1%} vs -35% → {'✅ PASS' if mdd <= 0.35 else '❌ FAIL'}")
print(f"  Sharpe:           {sharpe:.3f} vs 0.70 → {'✅ PASS' if sharpe >= 0.70 else '❌ FAIL'}")
print(f"  2024-25 bear %:   {bear_2024:.1%} vs <20% → {'✅ PASS' if bear_2024 < 0.20 else '❌ FAIL'}")

# Plot
fig, axes = plt.subplots(4, 1, figsize=(16, 20), gridspec_kw={"height_ratios": [3, 2, 1.5, 1]})
regime_colors = {"bull": "#2ecc71", "consolidation": "#f39c12", "bear": "#e74c3c"}

ax = axes[0]
ax.plot(df_bt.index, df_bt["strat_equity"], label="4H v3 Strategy", color="blue", linewidth=1.5)
ax.plot(df_bt.index, df_bt["bh_equity"], label="Buy & Hold", color="gray", linewidth=1, alpha=0.5)
ax.axvline(pd.Timestamp(TRAIN_END), color="red", linestyle="--", alpha=0.5, label="Train/Test")
ax.set_yscale("log")
ax.set_title("BTC-Alpha 4H v3 Backtest", fontsize=14)
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.fill_between(df_bt.index, df_bt["strat_drawdown"], 0, alpha=0.4, color="blue")
ax.fill_between(df_bt.index, df_bt["bh_drawdown"], 0, alpha=0.2, color="gray")
ax.axhline(-0.35, color="red", linestyle="--", label="35% DD Budget")
sl = df_bt["stoploss_trigger"]
if sl.any():
    ax.scatter(df_bt.index[sl], df_bt.loc[sl, "strat_drawdown"], color="red", s=80, marker="x")
ax.set_title("Drawdown")
ax.legend(loc="lower left")

ax = axes[2]
ax.fill_between(df_bt.index, df_bt["leverage"], 0, alpha=0.5, color="purple")
ax.set_title("Leverage")
ax.set_ylim(0, 2.0)

ax = axes[3]
for regime, color in regime_colors.items():
    mask = pred["regime"] == regime
    ax.fill_between(pred.index, 0, 1, where=mask, color=color, alpha=0.6, label=regime)
ax.set_title("Regime (Filtered)")
ax.set_yticks([])
ax.legend(loc="upper right", ncol=3)

plt.tight_layout()
plt.savefig(ROOT / "outputs" / "btc_backtest_4h_v3.png", dpi=150, bbox_inches="tight")
print(f"\nPlot saved: outputs/btc_backtest_4h_v3.png")
