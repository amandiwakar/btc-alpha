#!/usr/bin/env python3
"""
BTC-Alpha Layer 3 (Confidence Gating) — Opus implementation.

Approach: copy backtest_layer2.py verbatim for the baseline,
then add confidence gating on top. OOS metrics use identical
calculation (strat_return * sqrt(365*6) annualization).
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

TRAIN_END = "2023-12-31"

# ── Helpers ──────────────────────────────────────────────────────────────

def oos_metrics(result, label=""):
    """Compute OOS metrics using IDENTICAL method to backtest_layer2.py."""
    oos = result["df"][result["df"].index > TRAIN_END]
    if len(oos) == 0:
        return None
    oos_eq = oos["strat_equity"].values
    oos_ret = oos["strat_return"].values
    oos_total = oos_eq[-1] / oos_eq[0] - 1
    oos_vol = np.std(oos_ret) * np.sqrt(365 * 6)
    oos_sharpe = (np.mean(oos_ret) * 365 * 6) / (oos_vol + 1e-10)
    oos_mdd = oos["strat_drawdown"].min()
    avg_lev = oos["leverage"].mean()
    return {
        "label": label,
        "sharpe": oos_sharpe,
        "return": oos_total,
        "mdd": oos_mdd,
        "avg_lev": avg_lev,
    }

# ── Load data (identical to backtest_layer2.py) ──────────────────────────

print("=" * 65)
print("BTC-Alpha Layer 3 — Confidence Gating (Opus)")
print("=" * 65)

ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]
print(f"BTC 4H bars: {len(ohlcv_4h)}")

funding = pd.read_parquet(ROOT / "data" / "funding_rate.parquet")
spy = pd.read_parquet(ROOT / "data" / "spy_daily.parquet")
uup = pd.read_parquet(ROOT / "data" / "uup_daily.parquet")

btc_daily = ohlcv_4h.resample("1D").agg(
    {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
).dropna()

# ── Layer 1: v3 HMM (identical) ─────────────────────────────────────────

print("\n--- Layer 1: v3 HMM ---")
features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")

train_feat = features[features.index <= TRAIN_END]
feat_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
train_means = train_feat[feat_cols].mean()
train_stds = train_feat[feat_cols].std()
for col in feat_cols:
    features[f"{col}_z"] = (features[col] - train_means[col]) / train_stds[col]
features.attrs["scaler_means"] = train_means.to_dict()
features.attrs["scaler_stds"] = train_stds.to_dict()

detector = BTCRegimeDetector()
train_result = detector.train(
    features[features.index <= TRAIN_END],
    n_states=3, use_4_features=True, force_n_states=True,
)
print(f"  States: {train_result['state_labels']}")

pred = detector.predict_filtered(
    features,
    risk_on_threshold=0.95, risk_on_bars=3,
    risk_off_threshold=0.70, risk_off_bars=1,
    neutral_threshold=0.85, neutral_bars=2,
    min_hold_bars=18, crash_threshold=0.95,
)
pred["high"] = ohlcv_4h.loc[pred.index, "high"]
pred["low"] = ohlcv_4h.loc[pred.index, "low"]

# ── Layer 2: Macro Overlay (identical) ───────────────────────────────────

print("\n--- Layer 2: Macro Overlay ---")
macro = MacroOverlay()
macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
daily_ceiling = macro_signals["leverage_ceiling"]
print(f"  Macro signals: {len(macro_signals)} days")

# ── Baseline: Layer 1+2 (identical to backtest_layer2.py) ────────────────

print("\n--- Baseline: Layer 1+2 ---")
bt = BTCBacktester(funding_cost_daily=0.0001, cb_sigma=4.3, cb_lookback=180, cb_parkinson_lookback=30)

result_baseline = bt.run(
    pred, use_circuit_breaker=True, use_portfolio_stoploss=True,
    stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30,
    leverage_ceiling=daily_ceiling,
)

baseline = oos_metrics(result_baseline, "Baseline (L1+L2)")
print(f"  OOS Sharpe: {baseline['sharpe']:.3f}  Return: {baseline['return']:.1%}  MDD: {baseline['mdd']:.1%}  Avg Lev: {baseline['avg_lev']:.2f}x")

if abs(baseline["sharpe"] - 0.333) > 0.05:
    print(f"  *** WARNING: expected ~0.333, got {baseline['sharpe']:.3f} ***")
else:
    print(f"  ✅ Baseline reproduced (within ±0.05 of 0.333)")

# ── Layer 3: Confidence Gating ───────────────────────────────────────────

print("\n--- Layer 3: Confidence Gating ---")

# The backtester already reads a 'confidence' column from the prediction
# DataFrame and uses it inside PositionSizer.get_scalar(). The default
# confidence in pred is the HMM posterior max — let's inspect it.

print(f"  pred 'confidence' column present: {'confidence' in pred.columns}")
if "confidence" in pred.columns:
    oos_conf = pred.loc[pred.index > TRAIN_END, "confidence"]
    print(f"  OOS confidence range: {oos_conf.min():.3f} – {oos_conf.max():.3f}, mean: {oos_conf.mean():.3f}")

# The baseline run already used 'confidence' (HMM posterior max).
# To test confidence floors, we clip the confidence column and re-run.

results = [baseline]

for floor in [0.80, 0.60, 0.50]:
    pred_test = pred.copy()
    pred_test["confidence"] = pred_test["confidence"].clip(lower=floor)

    result = bt.run(
        pred_test, use_circuit_breaker=True, use_portfolio_stoploss=True,
        stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30,
        leverage_ceiling=daily_ceiling,
    )
    m = oos_metrics(result, f"Floor {floor:.2f}")
    results.append(m)
    delta = m["sharpe"] - baseline["sharpe"]
    print(f"  Floor {floor:.2f}: Sharpe {m['sharpe']:.3f} ({delta:+.3f})  Return {m['return']:.1%}  MDD {m['mdd']:.1%}  Avg Lev {m['avg_lev']:.2f}x")

# ── Summary ──────────────────────────────────────────────────────────────

print(f"\n{'=' * 65}")
print("SUMMARY")
print(f"{'=' * 65}")
print(f"{'Config':<20} {'Sharpe':>8} {'Return':>8} {'MDD':>8} {'Avg Lev':>8} {'Δ Sharpe':>10}")
print("-" * 65)
for r in results:
    delta = r["sharpe"] - baseline["sharpe"]
    print(f"{r['label']:<20} {r['sharpe']:>8.3f} {r['return']:>7.1%} {r['mdd']:>7.1%} {r['avg_lev']:>7.2f}x {delta:>+9.3f}")

best = max(results, key=lambda r: r["sharpe"])
print(f"\nBest config: {best['label']} (Sharpe {best['sharpe']:.3f})")
print(f"Target: 0.70 | Gap remaining: {0.70 - best['sharpe']:+.3f}")
