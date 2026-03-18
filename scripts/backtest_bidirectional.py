#!/usr/bin/env python3
"""
BTC-Alpha: Bidirectional Layer 2 — macro raises floor during favorable.

Compares:
  - v3+L2 ceiling-only (current baseline)
  - v3+L2 bidirectional (ceiling + floor)

When macro favorable: consolidation floor raised 0.5x → 0.75x
When macro unfavorable: ceiling caps at 0.5x (unchanged)

Key metric: average leverage during 2024 bull leg.

Usage:
    .venv/bin/python3 scripts/backtest_bidirectional.py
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

# ── Layer 1: v3 HMM ─────────────────────────────────────────────────────

features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
train = features[features.index <= TRAIN_END]
feat_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
means = train[feat_cols].mean()
stds = train[feat_cols].std()
for c in feat_cols:
    features[f"{c}_z"] = (features[c] - means[c]) / stds[c]
features.attrs["scaler_means"] = means.to_dict()
features.attrs["scaler_stds"] = stds.to_dict()

det = BTCRegimeDetector()
det.train(features[features.index <= TRAIN_END], n_states=3, use_4_features=True, force_n_states=True)

pred = det.predict_filtered(
    features, risk_on_threshold=0.95, risk_on_bars=3, risk_off_threshold=0.70,
    risk_off_bars=1, neutral_threshold=0.85, neutral_bars=2,
    min_hold_bars=18, crash_threshold=0.95,
)
pred["high"] = ohlcv_4h.loc[pred.index, "high"]
pred["low"] = ohlcv_4h.loc[pred.index, "low"]

print(f"Layer 1: {len(pred)} bars")

# ── Layer 2: Macro overlay ──────────────────────────────────────────────

macro = MacroOverlay()
macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
daily_ceiling = macro_signals["leverage_ceiling"]
daily_floor = macro_signals["leverage_floor"]

print(f"Layer 2: {len(macro_signals)} daily signals")

# Macro regime distribution
print("\nMacro regime distribution:")
for period_name, start, end in [
    ("Full", macro_signals.index[0], macro_signals.index[-1]),
    ("2024 bull", "2024-01-01", "2024-12-31"),
    ("2024 Q4 (strong bull)", "2024-10-01", "2024-12-31"),
    ("2025 H1", "2025-01-01", "2025-06-30"),
    ("Oct-Dec 2025 (bear)", "2025-10-01", "2025-12-31"),
    ("Jan-Mar 2026", "2026-01-01", "2026-03-12"),
]:
    chunk = macro_signals[start:end]
    if len(chunk) == 0:
        continue
    fav = (chunk["macro_regime"] == "favorable").mean()
    neu = (chunk["macro_regime"] == "neutral").mean()
    unf = (chunk["macro_regime"] == "unfavorable").mean()
    avg_ceil = chunk["leverage_ceiling"].mean()
    avg_floor = chunk["leverage_floor"].mean()
    print(f"  {period_name:>25}: fav={fav:.0%}, neu={neu:.0%}, unf={unf:.0%}, "
          f"avg_ceil={avg_ceil:.2f}x, avg_floor={avg_floor:.2f}x")

# ── Backtests ────────────────────────────────────────────────────────────

bt = BTCBacktester(funding_cost_daily=0.0001, cb_sigma=4.3, cb_lookback=180, cb_parkinson_lookback=30)
bt_params = dict(use_circuit_breaker=True, use_portfolio_stoploss=True,
                 stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30)

print("\nRunning backtests...")

# 1. L1 only (no macro)
r_l1 = bt.run(pred, **bt_params)

# 2. L1 + L2 ceiling only (previous baseline)
r_ceil = bt.run(pred, leverage_ceiling=daily_ceiling, **bt_params)

# 3. L1 + L2 bidirectional (ceiling + floor)
r_bidir = bt.run(pred, leverage_ceiling=daily_ceiling, leverage_floor=daily_floor, **bt_params)

# ── Average leverage comparison ──────────────────────────────────────────

print(f"\nAverage leverage by period:")
print(f"  {'Period':>25} {'L1 only':>10} {'L2 ceil':>10} {'L2 bidir':>10}")
for period_name, start, end in [
    ("2024 bull", "2024-01-01", "2024-12-31"),
    ("2024 Q4 strong bull", "2024-10-01", "2024-12-31"),
    ("2025 H1", "2025-01-01", "2025-06-30"),
    ("Oct-Nov 2025 bear", "2025-10-01", "2025-11-30"),
    ("Feb 2026 crash", "2026-02-01", "2026-02-28"),
]:
    for label, r in [("L1", r_l1), ("ceil", r_ceil), ("bidir", r_bidir)]:
        df = r["df"]
        chunk = df[start:end]
        if len(chunk) == 0:
            continue
    # Print all three
    l1_lev = r_l1["df"][start:end]["leverage"].mean()
    ceil_lev = r_ceil["df"][start:end]["leverage"].mean()
    bidir_lev = r_bidir["df"][start:end]["leverage"].mean()
    print(f"  {period_name:>25}: {l1_lev:>9.3f}x {ceil_lev:>9.3f}x {bidir_lev:>9.3f}x")

# ── Head-to-head ─────────────────────────────────────────────────────────

print(f"\n{'='*85}")
print("HEAD-TO-HEAD")
print(f"{'='*85}")
print(f"  {'Metric':<25} {'L1 only':>12} {'L2 ceil':>12} {'L2 bidir':>12} {'Buy&Hold':>12}")
print(f"  {'-'*73}")

s1 = r_l1["metrics"]["strategy"]
sc = r_ceil["metrics"]["strategy"]
sb = r_bidir["metrics"]["strategy"]
bh = r_l1["metrics"]["buy_hold"]

for key in ["total_return", "cagr", "max_drawdown", "sharpe", "sortino", "annual_vol"]:
    vals = [s1[key], sc[key], sb[key], bh[key]]
    if key in ["total_return", "cagr", "max_drawdown", "annual_vol"]:
        print(f"  {key:<25}" + "".join(f" {v:>11.1%}" for v in vals))
    else:
        print(f"  {key:<25}" + "".join(f" {v:>12.3f}" for v in vals))

print(f"\n  SL triggers: L1={r_l1['metrics']['stoploss_triggers']}, "
      f"ceil={r_ceil['metrics']['stoploss_triggers']}, bidir={r_bidir['metrics']['stoploss_triggers']}")

# OOS
for label, r in [("L1", r_l1), ("L2 ceil", r_ceil), ("L2 bidir", r_bidir)]:
    oos = r["df"][r["df"].index > TRAIN_END]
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
    "Oct-Nov 2025": ("2025-10-01", "2025-11-30"),
    "Feb 2026": ("2026-02-01", "2026-02-28"),
}
print(f"\nCrash Analysis:")
print(f"  {'Period':>15} {'L1':>10} {'L2 ceil':>10} {'L2 bidir':>10} {'BTC':>10}")
for cname, (cs, ce) in crash_periods.items():
    vals = []
    for r in [r_l1, r_ceil, r_bidir]:
        df = r["df"]
        m = (df.index >= cs) & (df.index <= ce)
        if m.sum() == 0:
            vals.append(0.0)
            continue
        vals.append((df.loc[m, "strat_equity"].iloc[-1] / df.loc[m, "strat_equity"].iloc[0]) - 1)
    # BTC
    df = r_l1["df"]
    m = (df.index >= cs) & (df.index <= ce)
    btc_r = (df.loc[m, "bh_equity"].iloc[-1] / df.loc[m, "bh_equity"].iloc[0]) - 1 if m.sum() > 0 else 0
    print(f"  {cname:>15}: {vals[0]:>9.1%} {vals[1]:>9.1%} {vals[2]:>9.1%} {btc_r:>9.1%}")

# ── Scorecard ────────────────────────────────────────────────────────────

mdd = abs(sb["max_drawdown"])
sharpe = sb["sharpe"]

print(f"\n{'='*85}")
print("SCORECARD — Bidirectional Layer 2")
print(f"{'='*85}")
print(f"  Max Drawdown:     {sb['max_drawdown']:.1%} vs -35% → {'✅ PASS' if mdd <= 0.35 else '❌ FAIL'}")
print(f"  Sharpe:           {sharpe:.3f} vs 0.70 → {'✅ PASS' if sharpe >= 0.70 else '❌ FAIL'}")
passed = sum([mdd <= 0.35, sharpe >= 0.70])
print(f"\n  Score: {passed}/2 {'🎯 ALL PASS' if passed == 2 else ''}")

# Improvement over ceiling-only
print(f"\n  vs ceiling-only baseline:")
print(f"    Sharpe: {sc['sharpe']:.3f} → {sb['sharpe']:.3f} ({sb['sharpe']-sc['sharpe']:+.3f})")
print(f"    Return: {sc['total_return']:.1%} → {sb['total_return']:.1%}")
print(f"    MDD: {sc['max_drawdown']:.1%} → {sb['max_drawdown']:.1%}")

# ── Plot ─────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(4, 1, figsize=(16, 20), gridspec_kw={"height_ratios": [3, 2, 1.5, 1]})

df1 = r_l1["df"]; dfc = r_ceil["df"]; dfb = r_bidir["df"]

ax = axes[0]
ax.plot(dfb.index, dfb["strat_equity"], label="L2 Bidirectional", color="blue", linewidth=1.5)
ax.plot(dfc.index, dfc["strat_equity"], label="L2 Ceiling-only", color="orange", linewidth=1, alpha=0.7)
ax.plot(df1.index, df1["strat_equity"], label="L1 only", color="gray", linewidth=1, alpha=0.4)
ax.plot(dfb.index, dfb["bh_equity"], label="Buy & Hold", color="lightgray", linewidth=1, alpha=0.3)
ax.axvline(pd.Timestamp(TRAIN_END), color="red", linestyle="--", alpha=0.5)
ax.set_yscale("log")
ax.set_title("BTC-Alpha: Bidirectional Macro Overlay", fontsize=14)
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.fill_between(dfb.index, dfb["strat_drawdown"], 0, alpha=0.4, color="blue", label="Bidir")
ax.fill_between(dfc.index, dfc["strat_drawdown"], 0, alpha=0.2, color="orange", label="Ceil")
ax.axhline(-0.35, color="red", linestyle="--")
ax.set_title("Drawdown")
ax.legend(loc="lower left")

ax = axes[2]
ax.fill_between(dfb.index, dfb["leverage"], 0, alpha=0.5, color="blue", label="Bidir")
ax.fill_between(dfc.index, dfc["leverage"], 0, alpha=0.2, color="orange", label="Ceil")
ax.set_title("Leverage (bidirectional vs ceiling-only)")
ax.set_ylim(0, 2.0)
ax.legend()

ax = axes[3]
ax.plot(macro_signals.index, macro_signals["leverage_ceiling"], color="green", label="Ceiling", linewidth=1)
ax.plot(macro_signals.index, macro_signals["leverage_floor"], color="purple", label="Floor", linewidth=1)
ax.fill_between(macro_signals.index, macro_signals["leverage_floor"], macro_signals["leverage_ceiling"], alpha=0.2, color="blue")
ax.set_title("Macro Leverage Band (Floor → Ceiling)")
ax.set_ylim(0, 2.0)
ax.legend()

plt.tight_layout()
plt.savefig(ROOT / "outputs" / "btc_backtest_bidirectional.png", dpi=150, bbox_inches="tight")
print(f"\nPlot saved: outputs/btc_backtest_bidirectional.png")
