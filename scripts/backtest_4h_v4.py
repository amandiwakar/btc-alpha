#!/usr/bin/env python3
"""
BTC-Alpha 4H Backtest v4 — contextual features per architecture spec §3.2.

New features vs v3:
  - vol_ratio_feat (42/168 self-normalizing) replaces absolute real_vol
  - drawdown_depth (price vs 90-bar high)
  - regime_duration (consecutive negative-momentum bars, normalized)
  - cum_return_60d (360-bar rolling return)

7 features total. Goal: bear% in 2024-2025 < 20%.

Usage:
    .venv/bin/python3 scripts/backtest_4h_v4.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from btc_alpha.data.features import compute_features
from btc_alpha.regime.hmm import BTCRegimeDetector
from btc_alpha.backtest.engine import BTCBacktester

# ── Load data ────────────────────────────────────────────────────────────

print("Loading 4H data...")
ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]
print(f"  4H bars: {len(ohlcv_4h)} ({ohlcv_4h.index[0]} to {ohlcv_4h.index[-1]})")

TRAIN_END = "2023-12-31"

# ── Compute v4 features ──────────────────────────────────────────────────

print("\nComputing v4 features (7 features incl. contextual)...")
features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v4")
print(f"  Bars after feature computation: {len(features)}")
print(f"  Windows: {features.attrs.get('window_config', {})}")

# Re-standardize using training period stats only
train_feat = features[features.index <= TRAIN_END]
test_feat = features[features.index > TRAIN_END]
print(f"  Train: {len(train_feat)} bars, Test: {len(test_feat)} bars")

feat_cols = ["vol_ratio_feat", "trend_strength", "vol_ratio", "signed_momentum",
             "drawdown_depth", "regime_duration", "cum_return_60d"]
train_means = train_feat[feat_cols].mean()
train_stds = train_feat[feat_cols].std()
for col in feat_cols:
    features[f"{col}_z"] = (features[col] - train_means[col]) / train_stds[col]
features.attrs["scaler_means"] = train_means.to_dict()
features.attrs["scaler_stds"] = train_stds.to_dict()

# ── Feature diagnostics ──────────────────────────────────────────────────

print("\nFeature statistics (training period):")
for col in feat_cols:
    vals = train_feat[col]
    print(f"  {col:>20}: mean={vals.mean():.4f}, std={vals.std():.4f}, "
          f"min={vals.min():.4f}, max={vals.max():.4f}")

# ── Train HMM ────────────────────────────────────────────────────────────

print("\nTraining 3-state HMM on 7 features...")
detector = BTCRegimeDetector()
train_result = detector.train(
    features[features.index <= TRAIN_END],
    n_states=3, use_7_features=True, force_n_states=True,
)
print(f"  States: {train_result['state_labels']}")
print(f"  Transition matrix:")
for i, row in enumerate(train_result['transmat']):
    label = train_result['state_labels'].get(i, f'state_{i}')
    print(f"    {label}: {[f'{v:.3f}' for v in row]}")

# Print emission means for each state
print("\n  Emission means per state:")
for i in range(3):
    label = train_result['state_labels'].get(i, f'state_{i}')
    means = detector.model.means_[i]
    feat_names = ["vol_ratio_f", "trend_str", "vol_ratio", "sgn_mom", "dd_depth", "reg_dur", "cum_ret"]
    vals = ", ".join(f"{n}={v:.3f}" for n, v in zip(feat_names, means))
    print(f"    {label}: {vals}")

detector.save(ROOT / "models" / "btc_hmm_4h_v4.pkl")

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

# ── Regime diagnostics ───────────────────────────────────────────────────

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

# 2024-2025 check — THE KEY METRIC
period_2024 = pred["2024-01-01":"2025-12-31"]
if len(period_2024) > 0:
    print("\n2024-2025 Period (target: bear < 20%):")
    for r in ["bull", "consolidation", "bear"]:
        pct = (period_2024["regime"] == r).mean()
        print(f"  {r}: {pct:.1%}")
    bear_pct = (period_2024["regime"] == "bear").mean()
    print(f"  Bear < 20% target → {'✅ PASS' if bear_pct < 0.20 else '❌ FAIL'}")

# Monthly breakdown for 2024-2025
print("\n  Monthly bear% (2024-2025):")
for year in [2024, 2025]:
    for month in range(1, 13):
        start = f"{year}-{month:02d}-01"
        if month == 12:
            end = f"{year+1}-01-01"
        else:
            end = f"{year}-{month+1:02d}-01"
        chunk = pred[start:end]
        if len(chunk) == 0:
            continue
        bp = (chunk["regime"] == "bear").mean()
        flag = " ⚠️" if bp > 0.30 else ""
        print(f"    {year}-{month:02d}: bear={bp:.0%}, bull={(chunk['regime']=='bull').mean():.0%}, "
              f"consol={(chunk['regime']=='consolidation').mean():.0%}{flag}")

# ── Backtest ─────────────────────────────────────────────────────────────

print("\nRunning backtest (CB: lookback=30, sigma=4.3)...")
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

# OOS metrics
oos = df_bt[df_bt.index > TRAIN_END]
if len(oos) > 0:
    oos_eq = oos["strat_equity"].values
    oos_dd = oos["strat_drawdown"].values
    oos_total = oos_eq[-1] / oos_eq[0] - 1
    oos_vol = np.std(oos["strat_return"].values) * np.sqrt(365 * 6)
    oos_sharpe = (np.mean(oos["strat_return"].values) * 365 * 6) / (oos_vol + 1e-10)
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

# ── Scorecard ────────────────────────────────────────────────────────────

mdd = abs(s["max_drawdown"])
sharpe = s["sharpe"]
bear_2024 = (period_2024["regime"] == "bear").mean() if len(period_2024) > 0 else 1.0

print(f"\n{'='*70}")
print("SCORECARD v4")
print(f"{'='*70}")
print(f"  Max Drawdown:     {-mdd:.1%} vs -35% → {'✅ PASS' if mdd <= 0.35 else '❌ FAIL'}")
print(f"  Sharpe:           {sharpe:.3f} vs 0.70 → {'✅ PASS' if sharpe >= 0.70 else '❌ FAIL'}")
print(f"  2024-25 bear %:   {bear_2024:.1%} vs <20% → {'✅ PASS' if bear_2024 < 0.20 else '❌ FAIL'}")
passed = sum([mdd <= 0.35, sharpe >= 0.70, bear_2024 < 0.20])
print(f"\n  Score: {passed}/3 {'🎯 ALL PASS' if passed == 3 else ''}")

# ── Plot ─────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(4, 1, figsize=(16, 20), gridspec_kw={"height_ratios": [3, 2, 1.5, 1]})
regime_colors = {"bull": "#2ecc71", "consolidation": "#f39c12", "bear": "#e74c3c"}

ax = axes[0]
ax.plot(df_bt.index, df_bt["strat_equity"], label="4H v4 Strategy", color="blue", linewidth=1.5)
ax.plot(df_bt.index, df_bt["bh_equity"], label="Buy & Hold", color="gray", linewidth=1, alpha=0.5)
ax.axvline(pd.Timestamp(TRAIN_END), color="red", linestyle="--", alpha=0.5, label="Train/Test")
ax.set_yscale("log")
ax.set_title("BTC-Alpha 4H v4 Backtest — Contextual Features", fontsize=14)
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.fill_between(df_bt.index, df_bt["strat_drawdown"], 0, alpha=0.4, color="blue")
ax.fill_between(df_bt.index, df_bt["bh_drawdown"], 0, alpha=0.2, color="gray")
ax.axhline(-0.35, color="red", linestyle="--", label="35% DD Budget")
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
plt.savefig(ROOT / "outputs" / "btc_backtest_4h_v4.png", dpi=150, bbox_inches="tight")
print(f"\nPlot saved: outputs/btc_backtest_4h_v4.png")
