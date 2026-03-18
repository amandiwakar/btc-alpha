#!/usr/bin/env python3
"""
BTC-Alpha: Rolling training window experiment.

Tests two training windows against the v3+L2 baseline (2021-2023):
  Window A: 2022-2024 (bear + recovery + bull)
  Window B: 2023-2025-Jan (recovery + full bull + early decline)

v3 features (4-feature, 60-bar momentum). Layer 2 macro overlay attached.

Usage:
    .venv/bin/python3 scripts/backtest_rolling_window.py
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

# ── Load data ────────────────────────────────────────────────────────────

print("Loading data...")
ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]

funding = pd.read_parquet(ROOT / "data" / "funding_rate.parquet")
spy = pd.read_parquet(ROOT / "data" / "spy_daily.parquet")
uup = pd.read_parquet(ROOT / "data" / "uup_daily.parquet")
btc_daily = ohlcv_4h.resample("1D").agg({"open": "first", "high": "max", "low": "min",
                                           "close": "last", "volume": "sum"}).dropna()

# ── Compute v3 features ──────────────────────────────────────────────────

features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
print(f"Total bars: {len(features)}")

# ── Layer 2 macro overlay ───────────────────────────────────────────────

macro = MacroOverlay()
macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
daily_ceiling = macro_signals["leverage_ceiling"]

# ── Define training windows ──────────────────────────────────────────────

windows = {
    "baseline (2021-2023)": ("2021-01-01", "2023-12-31", "2024-01-01"),
    "Window A (2022-2024)": ("2022-01-01", "2024-12-31", "2025-01-01"),
    "Window B (2023-2025Jan)": ("2023-01-01", "2025-01-31", "2025-02-01"),
}

filter_params = dict(
    risk_on_threshold=0.95, risk_on_bars=3,
    risk_off_threshold=0.70, risk_off_bars=1,
    neutral_threshold=0.85, neutral_bars=2,
    min_hold_bars=18, crash_threshold=0.95,
)
bt = BTCBacktester(funding_cost_daily=0.0001, cb_sigma=4.3, cb_lookback=180, cb_parkinson_lookback=30)
bt_params = dict(use_circuit_breaker=True, use_portfolio_stoploss=True,
                 stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30)

results = {}

for name, (train_start, train_end, oos_start) in windows.items():
    print(f"\n{'='*70}")
    print(f"  {name}: train {train_start} to {train_end}, OOS from {oos_start}")
    print(f"{'='*70}")

    # Standardize with this window's training stats
    feat = features.copy()
    train_mask = (feat.index >= train_start) & (feat.index <= train_end)
    train_data = feat[train_mask]
    print(f"  Training bars: {len(train_data)}")

    feat_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
    means = train_data[feat_cols].mean()
    stds = train_data[feat_cols].std()
    for c in feat_cols:
        feat[f"{c}_z"] = (feat[c] - means[c]) / stds[c]
    feat.attrs["scaler_means"] = means.to_dict()
    feat.attrs["scaler_stds"] = stds.to_dict()

    # Train HMM
    det = BTCRegimeDetector()
    tr = det.train(train_data, n_states=3, use_4_features=True, force_n_states=True)
    print(f"  States: {tr['state_labels']}")

    # Emission means
    feat_short = ["real_vol", "trend_str", "vol_ratio", "sgn_mom"]
    for i in range(3):
        label = tr['state_labels'].get(i, f'state_{i}')
        m = det.model.means_[i]
        vals = ", ".join(f"{n}={v:.2f}" for n, v in zip(feat_short, m))
        print(f"    {label}: {vals}")

    # Save model
    model_name = name.split("(")[1].rstrip(")").replace(" ", "_").replace("-", "_")
    det.save(ROOT / "models" / f"btc_hmm_4h_{model_name}.pkl")

    # Predictions on FULL dataset
    pred = det.predict_filtered(feat, **filter_params)
    pred["high"] = ohlcv_4h.loc[pred.index, "high"]
    pred["low"] = ohlcv_4h.loc[pred.index, "low"]

    # Regime distribution
    for period_name, pstart, pend in [
        ("2022 Bear (May-Dec)", "2022-05-01", "2022-12-31"),
        ("2024-2025", "2024-01-01", "2025-12-31"),
        ("2025 OOS (Feb-Mar)", "2025-02-01", "2026-03-12"),
        ("Nov 2025", "2025-11-01", "2025-11-30"),
        ("Feb 2026", "2026-02-01", "2026-02-28"),
    ]:
        chunk = pred[pstart:pend]
        if len(chunk) == 0:
            continue
        bear_pct = (chunk["regime"] == "bear").mean()
        bull_pct = (chunk["regime"] == "bull").mean()
        consol_pct = (chunk["regime"] == "consolidation").mean()
        print(f"  {period_name}: bull={bull_pct:.0%}, consol={consol_pct:.0%}, bear={bear_pct:.0%}")

    # Backtest with Layer 2
    result = bt.run(pred, leverage_ceiling=daily_ceiling, **bt_params)
    s = result["metrics"]["strategy"]
    bh = result["metrics"]["buy_hold"]

    # OOS metrics
    oos_df = result["df"][result["df"].index >= oos_start]
    oos_eq = oos_df["strat_equity"].values
    oos_ret = oos_df["strat_return"].values
    oos_total = oos_eq[-1] / oos_eq[0] - 1 if len(oos_eq) > 1 else 0
    oos_vol = np.std(oos_ret) * np.sqrt(365 * 6) if len(oos_ret) > 1 else 0
    oos_sharpe = (np.mean(oos_ret) * 365 * 6) / (oos_vol + 1e-10) if len(oos_ret) > 1 else 0
    oos_mdd = oos_df["strat_drawdown"].min() if len(oos_df) > 0 else 0

    p24 = pred["2024-01-01":"2025-12-31"]
    bear_2024 = (p24["regime"] == "bear").mean() if len(p24) > 0 else 1.0

    print(f"\n  FULL: return={s['total_return']:.1%}, MDD={s['max_drawdown']:.1%}, "
          f"Sharpe={s['sharpe']:.3f}, Sortino={s['sortino']:.3f}")
    print(f"  OOS ({oos_start}+): return={oos_total:.1%}, MDD={oos_mdd:.1%}, Sharpe={oos_sharpe:.3f}")
    print(f"  2024-25 bear%: {bear_2024:.1%}")

    # Crash analysis
    crash_periods = {
        "May 2021": ("2021-05-01", "2021-06-01"),
        "Luna/3AC": ("2022-05-01", "2022-07-15"),
        "FTX": ("2022-11-01", "2022-12-15"),
        "Oct-Nov 2025": ("2025-10-01", "2025-11-30"),
        "Feb 2026": ("2026-02-01", "2026-02-28"),
    }
    for cname, (cs, ce) in crash_periods.items():
        df_bt = result["df"]
        m = (df_bt.index >= cs) & (df_bt.index <= ce)
        if m.sum() == 0:
            continue
        sr = (df_bt.loc[m, "strat_equity"].iloc[-1] / df_bt.loc[m, "strat_equity"].iloc[0]) - 1
        br = (df_bt.loc[m, "bh_equity"].iloc[-1] / df_bt.loc[m, "bh_equity"].iloc[0]) - 1
        lev = df_bt.loc[m, "leverage"].mean()
        print(f"    {cname:>15}: strat={sr:>7.1%}, BTC={br:>7.1%}, avg_lev={lev:.2f}x")

    results[name] = {
        "pred": pred, "result": result, "metrics": s,
        "oos_total": oos_total, "oos_mdd": oos_mdd, "oos_sharpe": oos_sharpe,
        "bear_2024": bear_2024,
    }

# ── Summary comparison ───────────────────────────────────────────────────

print(f"\n\n{'='*85}")
print("SUMMARY COMPARISON")
print(f"{'='*85}")
print(f"  {'Window':<30} {'Full Ret':>10} {'MDD':>8} {'Sharpe':>8} {'OOS Ret':>10} {'OOS MDD':>9} {'OOS Shrp':>9} {'Bear24':>8}")
print(f"  {'-'*83}")
for name, r in results.items():
    s = r["metrics"]
    print(f"  {name:<30} {s['total_return']:>9.1%} {s['max_drawdown']:>7.1%} {s['sharpe']:>8.3f} "
          f"{r['oos_total']:>9.1%} {r['oos_mdd']:>8.1%} {r['oos_sharpe']:>8.3f} {r['bear_2024']:>7.1%}")

# Best window
best = min(results.items(), key=lambda x: abs(x[1]["metrics"]["max_drawdown"]))
print(f"\n  Best MDD: {best[0]}")
best_s = max(results.items(), key=lambda x: x[1]["metrics"]["sharpe"])
print(f"  Best Sharpe: {best_s[0]}")

# ── Plot ─────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(3, 1, figsize=(16, 15), gridspec_kw={"height_ratios": [3, 2, 1]})
colors = {"baseline (2021-2023)": "orange", "Window A (2022-2024)": "blue", "Window B (2023-2025Jan)": "green"}

ax = axes[0]
for name, r in results.items():
    df = r["result"]["df"]
    ax.plot(df.index, df["strat_equity"], label=name, color=colors[name], linewidth=1.5 if "A" in name else 1)
bh = results["baseline (2021-2023)"]["result"]["df"]
ax.plot(bh.index, bh["bh_equity"], label="Buy & Hold", color="gray", alpha=0.4)
ax.set_yscale("log")
ax.set_title("Rolling Training Window Comparison (v3 + Layer 2)", fontsize=14)
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)

ax = axes[1]
for name, r in results.items():
    df = r["result"]["df"]
    ax.fill_between(df.index, df["strat_drawdown"], 0, alpha=0.3, color=colors[name], label=name)
ax.axhline(-0.35, color="red", linestyle="--")
ax.set_title("Drawdown")
ax.legend(loc="lower left")

# Regime strips for Window A
ax = axes[2]
regime_colors = {"bull": "#2ecc71", "consolidation": "#f39c12", "bear": "#e74c3c"}
pred_a = results["Window A (2022-2024)"]["pred"]
for regime, color in regime_colors.items():
    mask = pred_a["regime"] == regime
    ax.fill_between(pred_a.index, 0, 1, where=mask, color=color, alpha=0.6, label=regime)
ax.set_title("Window A (2022-2024) Regime")
ax.set_yticks([])
ax.legend(loc="upper right", ncol=3)

plt.tight_layout()
plt.savefig(ROOT / "outputs" / "btc_backtest_rolling_window.png", dpi=150, bbox_inches="tight")
print(f"\nPlot saved: outputs/btc_backtest_rolling_window.png")
