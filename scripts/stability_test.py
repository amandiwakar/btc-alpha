#!/usr/bin/env python3
"""
Stability test: run the v3+L2 ceiling-only backtest N times with different
HMM random seeds to verify results are consistent.

Usage:
    .venv/bin/python3 scripts/stability_test.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from btc_alpha.data.features import compute_features
from btc_alpha.regime.hmm import BTCRegimeDetector
from btc_alpha.regime.macro_overlay import MacroOverlay
from btc_alpha.backtest.engine import BTCBacktester

N_RUNS = 10
TRAIN_END = "2023-12-31"

# ── Load data once ───────────────────────────────────────────────────────

print("Loading data...")
ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]

funding = pd.read_parquet(ROOT / "data" / "funding_rate.parquet")
spy = pd.read_parquet(ROOT / "data" / "spy_daily.parquet")
uup = pd.read_parquet(ROOT / "data" / "uup_daily.parquet")
btc_daily = ohlcv_4h.resample("1D").agg({"open": "first", "high": "max", "low": "min",
                                           "close": "last", "volume": "sum"}).dropna()

# Features (computed once)
features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
train = features[features.index <= TRAIN_END]
feat_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
means = train[feat_cols].mean()
stds = train[feat_cols].std()
for c in feat_cols:
    features[f"{c}_z"] = (features[c] - means[c]) / stds[c]
features.attrs["scaler_means"] = means.to_dict()
features.attrs["scaler_stds"] = stds.to_dict()

# Layer 2 (computed once)
macro = MacroOverlay()
macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
daily_ceiling = macro_signals["leverage_ceiling"]

# Backtester
bt = BTCBacktester(funding_cost_daily=0.0001, cb_sigma=4.3, cb_lookback=180, cb_parkinson_lookback=30)
bt_params = dict(use_circuit_breaker=True, use_portfolio_stoploss=True,
                 stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30)

filter_params = dict(
    risk_on_threshold=0.95, risk_on_bars=3, risk_off_threshold=0.70,
    risk_off_bars=1, neutral_threshold=0.85, neutral_bars=2,
    min_hold_bars=18, crash_threshold=0.95,
)

# ── Run N times ──────────────────────────────────────────────────────────

print(f"\nRunning {N_RUNS} iterations...\n")
results = []

for i in range(N_RUNS):
    det = BTCRegimeDetector()
    seed = i * 17 + 1  # Different seed each run: 1, 18, 35, 52, ...
    tr = det.train(features[features.index <= TRAIN_END],
                   n_states=3, use_4_features=True, force_n_states=True,
                   random_state=seed)

    pred = det.predict_filtered(features, **filter_params)
    pred["high"] = ohlcv_4h.loc[pred.index, "high"]
    pred["low"] = ohlcv_4h.loc[pred.index, "low"]

    # L2 ceiling-only backtest
    result = bt.run(pred, leverage_ceiling=daily_ceiling, **bt_params)
    s = result["metrics"]["strategy"]

    # OOS
    oos = result["df"][result["df"].index > TRAIN_END]
    oos_eq = oos["strat_equity"].values
    oos_ret = oos["strat_return"].values
    oos_total = oos_eq[-1] / oos_eq[0] - 1
    oos_mdd = oos["strat_drawdown"].min()
    oos_sharpe = (np.mean(oos_ret) * 365 * 6) / (np.std(oos_ret) * np.sqrt(365 * 6) + 1e-10)

    # 2024-25 bear%
    p24 = pred["2024-01-01":"2025-12-31"]
    bear_pct = (p24["regime"] == "bear").mean()

    # State labels
    labels = tr["state_labels"]

    row = {
        "run": i + 1,
        "total_return": s["total_return"],
        "mdd": s["max_drawdown"],
        "sharpe": s["sharpe"],
        "sortino": s["sortino"],
        "oos_return": oos_total,
        "oos_mdd": oos_mdd,
        "oos_sharpe": oos_sharpe,
        "bear_2024": bear_pct,
        "sl_triggers": result["metrics"]["stoploss_triggers"],
        "states": str(labels),
    }
    results.append(row)
    print(f"  Run {i+1:>2}: return={s['total_return']:>7.1%}, MDD={s['max_drawdown']:>7.1%}, "
          f"Sharpe={s['sharpe']:.3f}, OOS={oos_total:>7.1%}, bear24={bear_pct:.1%}")

# ── Summary statistics ───────────────────────────────────────────────────

df = pd.DataFrame(results)
print(f"\n{'='*80}")
print(f"STABILITY TEST RESULTS ({N_RUNS} runs)")
print(f"{'='*80}")

for col in ["total_return", "mdd", "sharpe", "sortino", "oos_return", "oos_mdd", "oos_sharpe", "bear_2024"]:
    vals = df[col]
    print(f"  {col:<15}: mean={vals.mean():>8.3f}, std={vals.std():>8.4f}, "
          f"min={vals.min():>8.3f}, max={vals.max():>8.3f}, "
          f"range={vals.max()-vals.min():>8.4f}")

# Consistency check
sharpe_cv = df["sharpe"].std() / abs(df["sharpe"].mean()) if df["sharpe"].mean() != 0 else float('inf')
mdd_cv = df["mdd"].std() / abs(df["mdd"].mean()) if df["mdd"].mean() != 0 else float('inf')

print(f"\n  Sharpe CV (std/mean): {sharpe_cv:.3f} {'✅ STABLE' if sharpe_cv < 0.10 else '⚠️ UNSTABLE' if sharpe_cv < 0.25 else '❌ HIGHLY VARIABLE'}")
print(f"  MDD CV (std/mean):   {mdd_cv:.3f} {'✅ STABLE' if mdd_cv < 0.10 else '⚠️ UNSTABLE' if mdd_cv < 0.25 else '❌ HIGHLY VARIABLE'}")

# How many runs pass MDD budget?
mdd_pass = (df["mdd"].abs() <= 0.35).sum()
print(f"\n  MDD < 35% budget: {mdd_pass}/{N_RUNS} runs pass")
print(f"  Sharpe > 0.25:    {(df['sharpe'] > 0.25).sum()}/{N_RUNS} runs")
print(f"  Sharpe > 0.30:    {(df['sharpe'] > 0.30).sum()}/{N_RUNS} runs")
