#!/usr/bin/env python3
"""
BTC-Alpha v5 + Layer 2: 120-bar momentum + macro overlay.

v3 → v5 change: signed_momentum window 60 → 120 bars (10d → 20d).
Hypothesis: longer momentum smooths over routine bull pullbacks,
reducing false bear calls from 57.6% to <35% in 2024-2025.

Usage:
    .venv/bin/python3 scripts/backtest_v5_layer2.py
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
from btc_alpha.regime.macro_overlay import MacroOverlay
from btc_alpha.backtest.engine import BTCBacktester

TRAIN_END = "2023-12-31"

# ── Load data ────────────────────────────────────────────────────────────

print("Loading data...")
ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]

funding = pd.read_parquet(ROOT / "data" / "funding_rate.parquet")
spy = pd.read_parquet(ROOT / "data" / "spy_daily.parquet")
uup = pd.read_parquet(ROOT / "data" / "uup_daily.parquet")
btc_daily = ohlcv_4h.resample("1D").agg({"open": "first", "high": "max", "low": "min",
                                           "close": "last", "volume": "sum"}).dropna()

# ── Compute v5 features (120-bar momentum) ───────────────────────────────

print("\n=== v5 Features: 120-bar momentum (20 days) ===")
feat_v5 = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v5")
print(f"  Bars: {len(feat_v5)}, momentum window: {feat_v5.attrs.get('window_config', {}).get('momentum', '?')}")

# Also compute v3 for comparison
feat_v3 = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")

# Re-standardize both with training stats
for features, label in [(feat_v5, "v5"), (feat_v3, "v3")]:
    train = features[features.index <= TRAIN_END]
    feat_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
    means = train[feat_cols].mean()
    stds = train[feat_cols].std()
    for c in feat_cols:
        features[f"{c}_z"] = (features[c] - means[c]) / stds[c]
    features.attrs["scaler_means"] = means.to_dict()
    features.attrs["scaler_stds"] = stds.to_dict()

# Quick momentum comparison
print("\n  Momentum comparison (2024-2025):")
m_v3 = feat_v3["2024-01-01":"2025-12-31"]["signed_momentum"]
m_v5 = feat_v5["2024-01-01":"2025-12-31"]["signed_momentum"]
print(f"    v3 (60-bar):  mean={m_v3.mean():.4f}, neg%={(m_v3<0).mean():.1%}, std={m_v3.std():.4f}")
print(f"    v5 (120-bar): mean={m_v5.mean():.4f}, neg%={(m_v5<0).mean():.1%}, std={m_v5.std():.4f}")

# ── Train v5 HMM ────────────────────────────────────────────────────────

print("\nTraining v5 HMM...")
det_v5 = BTCRegimeDetector()
train_result = det_v5.train(
    feat_v5[feat_v5.index <= TRAIN_END],
    n_states=3, use_4_features=True, force_n_states=True,
)
print(f"  States: {train_result['state_labels']}")
det_v5.save(ROOT / "models" / "btc_hmm_4h_v5.pkl")

# Also train v3 for comparison
det_v3 = BTCRegimeDetector()
det_v3.train(feat_v3[feat_v3.index <= TRAIN_END], n_states=3, use_4_features=True, force_n_states=True)

# ── Predictions ──────────────────────────────────────────────────────────

filter_params = dict(
    risk_on_threshold=0.95, risk_on_bars=3,
    risk_off_threshold=0.70, risk_off_bars=1,
    neutral_threshold=0.85, neutral_bars=2,
    min_hold_bars=18, crash_threshold=0.95,
)

pred_v5 = det_v5.predict_filtered(feat_v5, **filter_params)
pred_v5["high"] = ohlcv_4h.loc[pred_v5.index, "high"]
pred_v5["low"] = ohlcv_4h.loc[pred_v5.index, "low"]

pred_v3 = det_v3.predict_filtered(feat_v3, **filter_params)
pred_v3["high"] = ohlcv_4h.loc[pred_v3.index, "high"]
pred_v3["low"] = ohlcv_4h.loc[pred_v3.index, "low"]

# ── Regime comparison ────────────────────────────────────────────────────

print("\n=== REGIME COMPARISON ===")
for label, pred in [("v3 (60-bar mom)", pred_v3), ("v5 (120-bar mom)", pred_v5)]:
    p24 = pred["2024-01-01":"2025-12-31"]
    bear_pct = (p24["regime"] == "bear").mean()
    bull_pct = (p24["regime"] == "bull").mean()
    print(f"\n  {label} — 2024-2025:")
    for r in ["bull", "consolidation", "bear"]:
        print(f"    {r}: {(p24['regime'] == r).mean():.1%}")
    print(f"    Bear < 35% target → {'✅ PASS' if bear_pct < 0.35 else '❌ FAIL'}")

    # 2022 bear check
    p22 = pred["2022-05-01":"2022-12-31"]
    if len(p22) > 0:
        print(f"  {label} — 2022 Bear (May-Dec):")
        for r in ["bull", "consolidation", "bear"]:
            print(f"    {r}: {(p22['regime'] == r).mean():.1%}")

# ── Layer 2 macro overlay ───────────────────────────────────────────────

print("\n=== LAYER 2 MACRO OVERLAY ===")
macro = MacroOverlay()
macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
daily_ceiling = macro_signals["leverage_ceiling"]

# ── Backtests: v3 L1+L2 vs v5 L1+L2 ────────────────────────────────────

print("\nRunning backtests...")
bt = BTCBacktester(funding_cost_daily=0.0001, cb_sigma=4.3, cb_lookback=180, cb_parkinson_lookback=30)
bt_params = dict(use_circuit_breaker=True, use_portfolio_stoploss=True,
                 stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30)

result_v3_l2 = bt.run(pred_v3, leverage_ceiling=daily_ceiling, **bt_params)
result_v5_l2 = bt.run(pred_v5, leverage_ceiling=daily_ceiling, **bt_params)
result_v5_l1 = bt.run(pred_v5, **bt_params)  # v5 without macro, for reference

# ── Results ──────────────────────────────────────────────────────────────

print(f"\n{'='*85}")
print("HEAD-TO-HEAD: v3+L2 (baseline) vs v5+L2 (120-bar momentum) vs v5 L1-only")
print(f"{'='*85}")
print(f"  {'Metric':<25} {'v3+L2':>12} {'v5+L2':>12} {'v5 L1only':>12} {'Buy&Hold':>12}")
print(f"  {'-'*73}")

s3 = result_v3_l2["metrics"]["strategy"]
s5 = result_v5_l2["metrics"]["strategy"]
s5l1 = result_v5_l1["metrics"]["strategy"]
bh = result_v3_l2["metrics"]["buy_hold"]

for key in ["total_return", "cagr", "max_drawdown", "sharpe", "sortino", "annual_vol"]:
    vals = [s3[key], s5[key], s5l1[key], bh[key]]
    if key in ["total_return", "cagr", "max_drawdown", "annual_vol"]:
        print(f"  {key:<25}" + "".join(f" {v:>11.1%}" for v in vals))
    else:
        print(f"  {key:<25}" + "".join(f" {v:>12.3f}" for v in vals))

print(f"\n  CB triggers:  v3+L2={result_v3_l2['metrics']['cb_triggers']}, v5+L2={result_v5_l2['metrics']['cb_triggers']}")
print(f"  SL triggers:  v3+L2={result_v3_l2['metrics']['stoploss_triggers']}, v5+L2={result_v5_l2['metrics']['stoploss_triggers']}")

# OOS
for label, result in [("v3+L2", result_v3_l2), ("v5+L2", result_v5_l2), ("v5 L1", result_v5_l1)]:
    oos = result["df"][result["df"].index > TRAIN_END]
    if len(oos) > 0:
        eq = oos["strat_equity"].values
        ret = oos["strat_return"].values
        total = eq[-1] / eq[0] - 1
        vol = np.std(ret) * np.sqrt(365 * 6)
        sharpe = (np.mean(ret) * 365 * 6) / (vol + 1e-10)
        mdd = oos["strat_drawdown"].min()
        print(f"\n  {label} OOS: return={total:.1%}, MDD={mdd:.1%}, Sharpe={sharpe:.3f}")

# Crash analysis
crash_periods = {
    "May 2021": ("2021-05-01", "2021-06-01"),
    "Luna/3AC": ("2022-05-01", "2022-07-15"),
    "FTX": ("2022-11-01", "2022-12-15"),
    "Aug 2024": ("2024-08-01", "2024-08-15"),
    "Oct-Nov 2025": ("2025-10-01", "2025-11-30"),
    "Feb 2026": ("2026-02-01", "2026-02-28"),
}
print(f"\nCrash Analysis (v5+L2):")
for name, (start, end) in crash_periods.items():
    df5 = result_v5_l2["df"]
    m = (df5.index >= start) & (df5.index <= end)
    if m.sum() == 0:
        continue
    strat = (df5.loc[m, "strat_equity"].iloc[-1] / df5.loc[m, "strat_equity"].iloc[0]) - 1
    bh_r = (df5.loc[m, "bh_equity"].iloc[-1] / df5.loc[m, "bh_equity"].iloc[0]) - 1
    avg_lev = df5.loc[m, "leverage"].mean()
    print(f"  {name:>20}: strat={strat:>7.1%}, BTC={bh_r:>7.1%}, avg_lev={avg_lev:.2f}x")

# ── Scorecard ────────────────────────────────────────────────────────────

mdd = abs(s5[key] if key == "max_drawdown" else s5["max_drawdown"])
sharpe = s5["sharpe"]
p24_v5 = pred_v5["2024-01-01":"2025-12-31"]
bear_pct = (p24_v5["regime"] == "bear").mean()

print(f"\n{'='*85}")
print("SCORECARD — v5 + Layer 2 (120-bar momentum + macro overlay)")
print(f"{'='*85}")
print(f"  Max Drawdown:     {s5['max_drawdown']:.1%} vs -35% → {'✅ PASS' if abs(s5['max_drawdown']) <= 0.35 else '❌ FAIL'}")
print(f"  Sharpe:           {sharpe:.3f} vs 0.70 → {'✅ PASS' if sharpe >= 0.70 else '❌ FAIL'}")
print(f"  2024-25 bear %:   {bear_pct:.1%} vs <35% → {'✅ PASS' if bear_pct < 0.35 else '❌ FAIL'}")
passed = sum([abs(s5['max_drawdown']) <= 0.35, sharpe >= 0.70, bear_pct < 0.35])
print(f"\n  Score: {passed}/3 {'🎯 ALL PASS' if passed == 3 else ''}")

# ── Plot ─────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(4, 1, figsize=(16, 20), gridspec_kw={"height_ratios": [3, 2, 1.5, 1]})

df3 = result_v3_l2["df"]
df5 = result_v5_l2["df"]

ax = axes[0]
ax.plot(df5.index, df5["strat_equity"], label="v5+L2 (120-bar mom)", color="blue", linewidth=1.5)
ax.plot(df3.index, df3["strat_equity"], label="v3+L2 baseline", color="orange", linewidth=1, alpha=0.7)
ax.plot(df5.index, df5["bh_equity"], label="Buy & Hold", color="gray", linewidth=1, alpha=0.4)
ax.axvline(pd.Timestamp(TRAIN_END), color="red", linestyle="--", alpha=0.5)
ax.set_yscale("log")
ax.set_title("BTC-Alpha: v5+L2 (120-bar momentum) vs v3+L2 baseline", fontsize=14)
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.fill_between(df5.index, df5["strat_drawdown"], 0, alpha=0.4, color="blue", label="v5+L2")
ax.fill_between(df3.index, df3["strat_drawdown"], 0, alpha=0.2, color="orange", label="v3+L2")
ax.axhline(-0.35, color="red", linestyle="--")
ax.set_title("Drawdown")
ax.legend(loc="lower left")

ax = axes[2]
ax.fill_between(df5.index, df5["leverage"], 0, alpha=0.5, color="purple")
ax.set_title("Leverage (v5+L2)")
ax.set_ylim(0, 2.0)

regime_colors = {"bull": "#2ecc71", "consolidation": "#f39c12", "bear": "#e74c3c"}
ax = axes[3]
for regime, color in regime_colors.items():
    mask = pred_v5["regime"] == regime
    ax.fill_between(pred_v5.index, 0, 1, where=mask, color=color, alpha=0.6, label=regime)
ax.set_title("v5 HMM Regime")
ax.set_yticks([])
ax.legend(loc="upper right", ncol=3)

plt.tight_layout()
plt.savefig(ROOT / "outputs" / "btc_backtest_v5_layer2.png", dpi=150, bbox_inches="tight")
print(f"\nPlot saved: outputs/btc_backtest_v5_layer2.png")
