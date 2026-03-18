#!/usr/bin/env python3
"""
BTC-Alpha 4H Backtest — compare daily-equivalent and fast window presets.

Trains HMM on 4H bars (2021–2023 IS, 2024+ OOS), runs filtered regime
predictions with asymmetric transitions, and backtests with full risk stack.

Also runs 1H circuit breaker alongside 4H HMM for faster crash detection.

Usage:
    .venv/bin/python3 scripts/backtest_4h.py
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
from btc_alpha.backtest.engine import BTCBacktester

# ── Load data ────────────────────────────────────────────────────────────

print("Loading data...")
ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
ohlcv_1h = pd.read_parquet(ROOT / "data" / "btc_1h.parquet")

print(f"  4H bars: {len(ohlcv_4h)} ({ohlcv_4h.index[0]} to {ohlcv_4h.index[-1]})")
print(f"  1H bars: {len(ohlcv_1h)} ({ohlcv_1h.index[0]} to {ohlcv_1h.index[-1]})")

# Rename columns to match expected format
for df in [ohlcv_4h, ohlcv_1h]:
    df.columns = [c.lower() for c in df.columns]

# ── Train/test split ─────────────────────────────────────────────────────

TRAIN_END = "2023-12-31"
print(f"\nTrain: up to {TRAIN_END}, Test: after {TRAIN_END}")

# ── Run both window presets ──────────────────────────────────────────────

PRESETS = ["fast", "daily_equiv"]
results = {}

for preset in PRESETS:
    print(f"\n{'='*70}")
    print(f"PRESET: {preset}")
    print(f"{'='*70}")

    # Compute features
    features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset=preset)
    print(f"  Features: {len(features)} bars, windows: {features.attrs.get('window_config', {})}")

    # Split
    train_features = features[features.index <= TRAIN_END]
    test_features = features[features.index > TRAIN_END]
    print(f"  Train: {len(train_features)} bars ({train_features.index[0]} to {train_features.index[-1]})")
    print(f"  Test:  {len(test_features)} bars ({test_features.index[0]} to {test_features.index[-1]})")

    # Train HMM on training data
    print(f"\n  Training HMM...")
    detector = BTCRegimeDetector()
    train_result = detector.train(train_features, n_states=3, use_4_features=True, force_n_states=True)
    print(f"  States: {train_result['state_labels']}")
    print(f"  Transition matrix:")
    for i, row in enumerate(train_result['transmat']):
        label = train_result['state_labels'].get(i, f'state_{i}')
        print(f"    {label}: {[f'{v:.3f}' for v in row]}")

    # Save model
    model_path = ROOT / "models" / f"btc_hmm_4h_{preset}.pkl"
    detector.save(model_path)
    print(f"  Model saved to {model_path}")

    # Predict on FULL dataset (train + test) for equity curve
    # Standardize using train stats
    all_features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset=preset)

    # Re-standardize using training period stats only (no lookahead)
    train_only = all_features[all_features.index <= TRAIN_END]
    train_means = train_only[["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]].mean()
    train_stds = train_only[["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]].std()
    for col in ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]:
        all_features[f"{col}_z"] = (all_features[col] - train_means[col]) / train_stds[col]
    all_features.attrs["scaler_means"] = train_means.to_dict()
    all_features.attrs["scaler_stds"] = train_stds.to_dict()

    # Filtered predictions with asymmetric transitions
    # Recalibrated for 4H: 18-bar min hold (3 days), same posterior thresholds
    print(f"\n  Running filtered regime predictions (asymmetric transitions)...")
    pred = detector.predict_filtered(
        all_features,
        risk_on_threshold=0.95,
        risk_on_bars=3,
        risk_off_threshold=0.70,
        risk_off_bars=1,
        neutral_threshold=0.85,
        neutral_bars=2,
        min_hold_bars=18,       # 3 days at 4H (was 3 bars on daily)
        crash_threshold=0.95,
    )

    # Add high/low for circuit breaker
    pred["high"] = ohlcv_4h.loc[pred.index, "high"]
    pred["low"] = ohlcv_4h.loc[pred.index, "low"]

    # Diagnostics: regime distribution and transitions
    raw_trans = (pred["regime_raw"].values[1:] != pred["regime_raw"].values[:-1]).sum()
    filt_trans = (pred["regime"].values[1:] != pred["regime"].values[:-1]).sum()
    print(f"  Raw transitions: {raw_trans}")
    print(f"  Filtered transitions: {filt_trans}")

    for r in ["bull", "consolidation", "bear"]:
        pct = (pred["regime"] == r).mean()
        print(f"  Time in {r}: {pct:.1%}")

    # Posterior confidence distribution
    confidence = pred["confidence"]
    print(f"  Posterior confidence: mean={confidence.mean():.3f}, "
          f"p>0.8={( confidence > 0.8).mean():.1%}, "
          f"p>0.9={(confidence > 0.9).mean():.1%}")

    # Key question: 2022 bear market behavior
    bear_2022 = pred["2022-05-01":"2022-12-31"]
    if len(bear_2022) > 0:
        bear_regime_dist = bear_2022["regime"].value_counts(normalize=True)
        bear_avg_conf = bear_2022["confidence"].mean()
        bull_flips = ((bear_2022["regime"] == "bull") & (bear_2022["regime"].shift(1) != "bull")).sum()
        print(f"\n  === 2022 BEAR MARKET (May-Dec) ===")
        for r, pct in bear_regime_dist.items():
            print(f"    {r}: {pct:.1%}")
        print(f"    Mean confidence: {bear_avg_conf:.3f}")
        print(f"    Bull flips (false risk-on): {bull_flips}")

    # Backtest
    print(f"\n  Running backtest...")
    bt = BTCBacktester(funding_cost_daily=0.0001)
    result = bt.run(pred, use_circuit_breaker=True, use_portfolio_stoploss=True,
                     stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30)  # 30 bars = 5 days at 4H

    df_bt = result["df"]
    metrics = result["metrics"]

    # OOS metrics only
    oos_mask = df_bt.index > TRAIN_END
    if oos_mask.sum() > 0:
        oos = df_bt[oos_mask]
        oos_ret = oos["strat_return"].values
        oos_eq = oos["strat_equity"].values
        oos_dd = oos["strat_drawdown"].values
        oos_years = len(oos) / (365 * 6)
        oos_total = oos_eq[-1] / oos_eq[0] - 1
        oos_vol = np.std(oos_ret) * np.sqrt(365 * 6)
        oos_sharpe = (np.mean(oos_ret) * 365 * 6) / (oos_vol + 1e-10)
        oos_mdd = oos_dd.min()
        print(f"\n  === OOS METRICS ({TRAIN_END} to end) ===")
        print(f"    Total return: {oos_total:.1%}")
        print(f"    Max drawdown: {oos_mdd:.1%}")
        print(f"    Sharpe: {oos_sharpe:.3f}")

    print(f"\n  === FULL PERIOD METRICS ===")
    s = metrics["strategy"]
    b = metrics["buy_hold"]
    print(f"  {'Metric':<25} {'Strategy':>15} {'Buy & Hold':>15}")
    print(f"  {'-'*55}")
    for key in ["total_return", "cagr", "max_drawdown", "sharpe", "sortino", "annual_vol"]:
        sv, bv = s[key], b[key]
        if key in ["total_return", "cagr", "max_drawdown", "annual_vol"]:
            print(f"  {key:<25} {sv:>14.1%} {bv:>14.1%}")
        else:
            print(f"  {key:<25} {sv:>15.3f} {bv:>15.3f}")

    mdd = s["max_drawdown"]
    print(f"\n  MAX DRAWDOWN CHECK: {mdd:.1%} vs 35% budget → {'✅ PASS' if abs(mdd) <= 0.35 else '❌ FAIL'}")
    print(f"  CB triggers: {metrics['cb_triggers']}")
    print(f"  Stop-loss triggers: {metrics['stoploss_triggers']}")

    # Crash period analysis
    crash_periods = {
        "May 2021 Crash": ("2021-05-01", "2021-06-01"),
        "Luna/3AC (Jun 2022)": ("2022-05-01", "2022-07-15"),
        "FTX (Nov 2022)": ("2022-11-01", "2022-12-15"),
    }
    print(f"\n  Crash Period Analysis:")
    for name, (start, end) in crash_periods.items():
        mask = (df_bt.index >= start) & (df_bt.index <= end)
        if mask.sum() == 0:
            continue
        period = df_bt[mask]
        triggers = period["cb_trigger"].sum()
        avg_lev = period["leverage"].mean()
        bh_ret = (period["bh_equity"].iloc[-1] / period["bh_equity"].iloc[0]) - 1
        strat_ret = (period["strat_equity"].iloc[-1] / period["strat_equity"].iloc[0]) - 1
        print(f"    {name:>25}: CB={triggers}, avg_lev={avg_lev:.2f}, BTC={bh_ret:.1%}, strat={strat_ret:.1%}")

    results[preset] = {
        "df": df_bt,
        "metrics": metrics,
        "pred": pred,
        "detector": detector,
    }

# ── Comparison ───────────────────────────────────────────────────────────

print(f"\n{'='*70}")
print("COMPARISON: Fast vs Daily-Equivalent Windows")
print(f"{'='*70}")
print(f"\n  {'Metric':<25} {'Fast':>15} {'Daily-Equiv':>15} {'Daily (v2)':>15}")
print(f"  {'-'*70}")

# Daily v2 metrics from earlier run for reference
daily_ref = {"total_return": 3.228, "cagr": 0.264, "max_drawdown": -0.567,
             "sharpe": 0.827, "sortino": 0.734, "annual_vol": 0.361}

for key in ["total_return", "cagr", "max_drawdown", "sharpe", "sortino", "annual_vol"]:
    fast = results["fast"]["metrics"]["strategy"][key]
    de = results["daily_equiv"]["metrics"]["strategy"][key]
    dv = daily_ref.get(key, 0)
    if key in ["total_return", "cagr", "max_drawdown", "annual_vol"]:
        print(f"  {key:<25} {fast:>14.1%} {de:>14.1%} {dv:>14.1%}")
    else:
        print(f"  {key:<25} {fast:>15.3f} {de:>15.3f} {dv:>15.3f}")

# ── Plot ─────────────────────────────────────────────────────────────────

print("\nGenerating plots...")
fig, axes = plt.subplots(4, 1, figsize=(16, 20), gridspec_kw={"height_ratios": [3, 2, 1.5, 1]})
regime_colors = {"bull": "#2ecc71", "consolidation": "#f39c12", "bear": "#e74c3c"}

# Use fast preset for main plots (expected to be the better one)
df_plot = results["fast"]["df"]
df_de = results["daily_equiv"]["df"]

# 1. Equity curves
ax = axes[0]
ax.plot(df_plot.index, df_plot["strat_equity"], label="4H Fast", color="blue", linewidth=1.5)
ax.plot(df_de.index, df_de["strat_equity"], label="4H Daily-Equiv", color="cyan", linewidth=1, alpha=0.7)
ax.plot(df_plot.index, df_plot["bh_equity"], label="1x Buy & Hold", color="gray", linewidth=1, alpha=0.5)
ax.axvline(pd.Timestamp(TRAIN_END), color="red", linestyle="--", alpha=0.5, label="Train/Test Split")
ax.set_yscale("log")
ax.set_title("4H Backtest: Equity Curves", fontsize=14)
ax.set_ylabel("Equity (log)")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)

# 2. Drawdown
ax = axes[1]
ax.fill_between(df_plot.index, df_plot["strat_drawdown"], 0, alpha=0.4, color="blue", label="4H Fast")
ax.fill_between(df_plot.index, df_plot["bh_drawdown"], 0, alpha=0.2, color="gray", label="Buy & Hold")
ax.axhline(-0.35, color="red", linestyle="--", alpha=0.7, label="35% DD Budget")
sl_mask = df_plot["stoploss_trigger"]
if sl_mask.any():
    ax.scatter(df_plot.index[sl_mask], df_plot.loc[sl_mask, "strat_drawdown"],
               color="red", zorder=5, s=80, marker="x", label="Stop-loss")
ax.set_title("Drawdown")
ax.set_ylabel("Drawdown")
ax.legend(loc="lower left")

# 3. Leverage
ax = axes[2]
ax.fill_between(df_plot.index, df_plot["leverage"], 0, alpha=0.5, color="purple")
ax.set_title("Leverage Over Time")
ax.set_ylabel("Leverage (x)")
ax.set_ylim(0, 2.0)

# 4. Regime
ax = axes[3]
pred_fast = results["fast"]["pred"]
for regime, color in regime_colors.items():
    mask = pred_fast["regime"] == regime
    ax.fill_between(pred_fast.index, 0, 1, where=mask, color=color, alpha=0.6, label=regime)
ax.set_title("Regime Timeline (4H Fast, Filtered)")
ax.set_yticks([])
ax.legend(loc="upper right", ncol=3)

plt.tight_layout()
plot_path = ROOT / "outputs" / "btc_backtest_4h.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"Plot saved to {plot_path}")

# ── Summary verdict ──────────────────────────────────────────────────────

fast_mdd = abs(results["fast"]["metrics"]["strategy"]["max_drawdown"])
de_mdd = abs(results["daily_equiv"]["metrics"]["strategy"]["max_drawdown"])
best = "fast" if fast_mdd < de_mdd else "daily_equiv"
best_mdd = min(fast_mdd, de_mdd)

print(f"\n{'='*70}")
print(f"VERDICT")
print(f"{'='*70}")
print(f"  Best preset: {best} (MDD: {best_mdd:.1%})")
if best_mdd <= 0.35:
    print(f"  ✅ WITHIN 35% drawdown budget — ready for paper trading setup")
elif best_mdd <= 0.40:
    print(f"  ⚠️  Close to budget ({best_mdd:.1%}) — paper trading viable, continue iterating")
else:
    print(f"  ❌ Still above budget ({best_mdd:.1%}) — need further work")
    print(f"  Consider: tighter risk-on thresholds, exogenous features (on-chain, funding rates)")
