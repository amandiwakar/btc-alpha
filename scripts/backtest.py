"""Run full backtest: compare old (buggy) vs new (fixed) regime-gated strategy."""
import sys
sys.path.insert(0, "/Users/amandiwakar/.openclaw/workspace/btc-alpha")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from btc_alpha.data.features import compute_features
from btc_alpha.regime.hmm import BTCRegimeDetector
from btc_alpha.backtest.engine import BTCBacktester

# Load data and model
ohlcv = pd.read_parquet("data/btc_ohlcv.parquet")
features = compute_features(ohlcv, include_asymmetry=True)

detector = BTCRegimeDetector()
detector.load("models/btc_hmm_v2.pkl")

# Filtered online predictions
print("Running filtered regime predictions...")
pred = detector.predict_filtered(features)

# Ensure high/low are available for Parkinson CB
ohlcv.columns = [c.lower() for c in ohlcv.columns]
pred["high"] = ohlcv.loc[pred.index, "high"]
pred["low"] = ohlcv.loc[pred.index, "low"]

# ---- Run backtests ----
print("Running backtests...")

# 1. New fixed backtest (all fixes)
bt_new = BTCBacktester(funding_cost_daily=0.0001)
result_new = bt_new.run(pred, use_circuit_breaker=True, use_portfolio_stoploss=True,
                         stoploss_dd_threshold=-0.30, stoploss_cooldown_days=5)

# 2. Leverage-fix-only (no regime fixes — use raw regime, no stoploss)
pred_raw = pred.copy()
pred_raw["regime"] = pred_raw["regime_raw"]  # use unfiltered regimes
bt_levfix = BTCBacktester(funding_cost_daily=0.0001)
result_levfix = bt_levfix.run(pred_raw, use_circuit_breaker=True, use_portfolio_stoploss=False)

df = result_new["df"]
metrics = result_new["metrics"]
df_levfix = result_levfix["df"]
metrics_levfix = result_levfix["metrics"]

# Print results
print(f"\n{'='*70}")
print("BACKTEST RESULTS (v2 — All Fixes)")
print(f"{'='*70}")
print(f"Period: {df.index[0].date()} to {df.index[-1].date()} ({len(df)} days)")

print(f"\n{'Metric':<25} {'New Strategy':>15} {'Lev-Fix Only':>15} {'Buy & Hold':>15}")
print("-" * 70)
for key in ["total_return", "cagr", "max_drawdown", "sharpe", "sortino", "annual_vol"]:
    s = metrics["strategy"][key]
    lf = metrics_levfix["strategy"][key]
    b = metrics["buy_hold"][key]
    if key in ["total_return", "cagr", "max_drawdown", "annual_vol"]:
        print(f"{key:<25} {s:>14.1%} {lf:>14.1%} {b:>14.1%}")
    else:
        print(f"{key:<25} {s:>15.3f} {lf:>15.3f} {b:>15.3f}")

print(f"\n{'Regime Distribution (new):'}")
for r in ["bull", "consolidation", "bear"]:
    print(f"  Time in {r}: {metrics[f'time_in_{r}']:.1%}")
print(f"  Regime transitions (filtered): {metrics['regime_transitions']}")
print(f"  Circuit breaker triggers: {metrics['cb_triggers']}")
print(f"  Portfolio stop-loss triggers: {metrics['stoploss_triggers']}")

# Raw vs filtered transitions
raw_trans = (pred["regime_raw"].values[1:] != pred["regime_raw"].values[:-1]).sum()
filt_trans = metrics["regime_transitions"]
print(f"\n  Raw transitions: {raw_trans}")
print(f"  Filtered transitions: {filt_trans}")

# Drawdown budget check
strat_mdd = metrics["strategy"]["max_drawdown"]
print(f"\n{'='*70}")
print(f"MAX DRAWDOWN CHECK: {strat_mdd:.1%} vs 35% budget → {'✅ PASS' if abs(strat_mdd) <= 0.35 else '❌ FAIL'}")
print(f"LEVERAGE FIX ALONE MDD: {metrics_levfix['strategy']['max_drawdown']:.1%}")
print(f"SHARPE: Strategy {metrics['strategy']['sharpe']:.3f} vs B&H {metrics['buy_hold']['sharpe']:.3f} → {'✅ BETTER' if metrics['strategy']['sharpe'] > metrics['buy_hold']['sharpe'] else '❌ WORSE'}")
print(f"{'='*70}")

# Sanity check: 0.5x on -74% BTC should lose ~50%
print(f"\nSANITY CHECK:")
print(f"  BTC total return: {metrics['buy_hold']['total_return']:.1%}")
print(f"  BTC max drawdown: {metrics['buy_hold']['max_drawdown']:.1%}")

# Circuit breaker analysis
print(f"\nCircuit Breaker Analysis:")
crash_periods = {
    "COVID (Mar 2020)": ("2020-03-01", "2020-04-01"),
    "May 2021 Crash": ("2021-05-01", "2021-06-01"),
    "Luna/3AC (Jun 2022)": ("2022-05-01", "2022-07-15"),
    "FTX (Nov 2022)": ("2022-11-01", "2022-12-15"),
}
for name, (start, end) in crash_periods.items():
    mask = (df.index >= start) & (df.index <= end)
    if mask.sum() == 0:
        continue
    triggers = df.loc[mask, "cb_trigger"].sum()
    avg_lev = df.loc[mask, "leverage"].mean()
    bh_ret = (df.loc[mask, "bh_equity"].iloc[-1] / df.loc[mask, "bh_equity"].iloc[0]) - 1
    strat_ret_period = (df.loc[mask, "strat_equity"].iloc[-1] / df.loc[mask, "strat_equity"].iloc[0]) - 1
    print(f"  {name:>25}: CB={triggers}, avg_lev={avg_lev:.2f}, BTC={bh_ret:.1%}, strat={strat_ret_period:.1%}")

# Stop-loss analysis
sl_dates = df.index[df["stoploss_trigger"]]
if len(sl_dates) > 0:
    print(f"\nPortfolio Stop-Loss Events:")
    for d in sl_dates:
        eq = df.loc[d, "strat_equity"]
        dd = df.loc[d, "strat_drawdown"]
        print(f"  {d.date()}: equity={eq:.4f}, drawdown={dd:.1%}")
else:
    print(f"\nPortfolio stop-loss did not trigger.")

# ---- PLOTTING ----
fig, axes = plt.subplots(4, 1, figsize=(16, 18), gridspec_kw={"height_ratios": [3, 2, 1.5, 1]})

regime_colors = {"bull": "#2ecc71", "consolidation": "#f39c12", "bear": "#e74c3c"}

# 1. Equity curves
ax = axes[0]
ax.plot(df.index, df["strat_equity"], label="Regime-Gated v2 (all fixes)", color="blue", linewidth=1.5)
ax.plot(df.index, df_levfix["strat_equity"], label="Regime-Gated (lev-fix only)", color="cyan", linewidth=1, alpha=0.7)
ax.plot(df.index, df["bh_equity"], label="1x Buy & Hold", color="gray", linewidth=1, alpha=0.7)
ax.set_yscale("log")
ax.set_title("Equity Curves: v2 vs Lev-Fix-Only vs Buy & Hold", fontsize=14)
ax.set_ylabel("Equity (log scale)")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

# 2. Drawdown
ax = axes[1]
ax.fill_between(df.index, df["strat_drawdown"], 0, alpha=0.4, color="blue", label="Strategy v2")
ax.fill_between(df.index, df["bh_drawdown"], 0, alpha=0.3, color="gray", label="Buy & Hold")
ax.axhline(-0.35, color="red", linestyle="--", alpha=0.7, label="35% DD Budget")
# Mark stop-loss triggers
sl_mask = df["stoploss_trigger"]
if sl_mask.any():
    ax.scatter(df.index[sl_mask], df.loc[sl_mask, "strat_drawdown"], color="red", zorder=5, s=80, marker="x", label="Stop-loss")
ax.set_title("Drawdown Comparison")
ax.set_ylabel("Drawdown")
ax.legend(loc="lower left")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

# 3. Leverage
ax = axes[2]
ax.fill_between(df.index, df["leverage"], 0, alpha=0.5, color="purple")
ax.set_title("Leverage Over Time")
ax.set_ylabel("Leverage (x)")
ax.set_ylim(0, 2.5)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

# 4. Regime timeline
ax = axes[3]
for regime, color in regime_colors.items():
    mask = df["regime"] == regime
    ax.fill_between(df.index, 0, 1, where=mask, color=color, alpha=0.6, label=regime)
ax.set_title("Regime Timeline (Filtered)")
ax.set_yticks([])
ax.legend(loc="upper right", ncol=3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

plt.tight_layout()
plt.savefig("outputs/btc_backtest_v2.png", dpi=150, bbox_inches="tight")
print(f"\nPlot saved to outputs/btc_backtest_v2.png")
