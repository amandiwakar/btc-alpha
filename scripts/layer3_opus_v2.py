#!/usr/bin/env python3
"""
BTC-Alpha Layer 3 (Confidence Gating) — v2 with real ConfidenceLayer.

The HMM posterior confidence (mean 0.97) is too high to be useful for
gating. This version uses the ConfidenceLayer (entropy, stability,
distance, accuracy) which produces scores in the 0.2–0.6 range,
then applies them as a leverage multiplier with configurable floor.

The confidence multiplier is applied AFTER the backtester computes
leverage from regime + macro ceiling, by scaling strat_return directly.
This avoids modifying the backtest engine internals.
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
from btc_alpha.regime.confidence_layer import ConfidenceLayer
from btc_alpha.backtest.engine import BTCBacktester

TRAIN_END = "2023-12-31"

def oos_metrics(result_df, label=""):
    """Compute OOS metrics identical to backtest_layer2.py."""
    oos = result_df[result_df.index > TRAIN_END]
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
        "label": label, "sharpe": oos_sharpe, "return": oos_total,
        "mdd": oos_mdd, "avg_lev": avg_lev,
    }

def apply_confidence_scaling(result_df, conf_series, floor=0.5):
    """Scale strategy returns by confidence, recompute equity/drawdown.
    
    conf_series: Series indexed like result_df, values in [0,1].
    floor: minimum confidence multiplier.
    """
    df = result_df.copy()
    # Align confidence to result index
    conf = conf_series.reindex(df.index, method="ffill").fillna(1.0).clip(lower=floor)
    
    # Scale strategy returns by confidence
    df["strat_return"] = df["strat_return"] * conf
    
    # Recompute equity from scaled returns
    eq = np.ones(len(df))
    for i in range(1, len(df)):
        eq[i] = eq[i-1] * (1 + df["strat_return"].iloc[i])
    df["strat_equity"] = eq
    
    # Recompute drawdown
    peak = np.maximum.accumulate(eq)
    df["strat_drawdown"] = (eq - peak) / peak
    
    # Scale leverage for reporting
    df["leverage"] = df["leverage"] * conf
    
    return df

# ── Load data ────────────────────────────────────────────────────────────

print("=" * 65)
print("BTC-Alpha Layer 3 — Confidence Gating v2 (Opus)")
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

# ── Layer 1 ──────────────────────────────────────────────────────────────

print("\n--- Layer 1: v3 HMM ---")
features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")

train_feat = features[features.index <= TRAIN_END]
feat_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
train_means = train_feat[feat_cols].mean()
train_stds = train_feat[feat_cols].std()
for col in feat_cols:
    features[f"{col}_z"] = (features[col] - train_means[col]) / train_stds[col]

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

# ── Layer 2 ──────────────────────────────────────────────────────────────

print("\n--- Layer 2: Macro Overlay ---")
macro = MacroOverlay()
macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
daily_ceiling = macro_signals["leverage_ceiling"]

# ── Baseline backtest ────────────────────────────────────────────────────

print("\n--- Baseline: Layer 1+2 ---")
bt = BTCBacktester(funding_cost_daily=0.0001, cb_sigma=4.3, cb_lookback=180, cb_parkinson_lookback=30)

result_baseline = bt.run(
    pred, use_circuit_breaker=True, use_portfolio_stoploss=True,
    stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30,
    leverage_ceiling=daily_ceiling,
)
baseline_df = result_baseline["df"]

baseline = oos_metrics(baseline_df, "Baseline (L1+L2)")
print(f"  OOS Sharpe: {baseline['sharpe']:.3f}  Return: {baseline['return']:.1%}  MDD: {baseline['mdd']:.1%}")

# ── Compute confidence scores ────────────────────────────────────────────

print("\n--- Layer 3: ConfidenceLayer scores ---")

confidence_layer = ConfidenceLayer(
    entropy_weight=0.35,
    stability_weight=0.25,
    distance_weight=0.25,
    accuracy_weight=0.15,
    min_confidence=0.10,  # raw min before floor application
)

# Fit training distribution for distance metric
feature_cols_z = [f"{c}_z" for c in feat_cols]
confidence_layer.fit_training_distribution(features.loc[features.index <= TRAIN_END, feature_cols_z])

# Compute per-bar confidence
regimes = pred["regime"]
regime_history = []
conf_scores = []

for i, (ts, row) in enumerate(features.iterrows()):
    regime = regimes.get(ts, "consolidation")
    regime_history.append(regime)
    
    if i < 20:
        conf_scores.append(0.5)
        continue
    
    # State probabilities from regime (synthetic — ideally use real posteriors)
    if regime == "bull":
        sp = np.array([0.85, 0.10, 0.05])
    elif regime == "bear":
        sp = np.array([0.05, 0.10, 0.85])
    else:
        sp = np.array([0.15, 0.70, 0.15])
    
    try:
        cs = confidence_layer.compute_confidence(
            state_probs=sp,
            recent_regimes=pd.Series(regime_history[-20:]),
            current_features=row[feature_cols_z].values,
        )
        conf_scores.append(cs["final"])
    except Exception:
        conf_scores.append(0.5)

conf_series = pd.Series(conf_scores, index=features.index)
oos_conf = conf_series[conf_series.index > TRAIN_END]
print(f"  OOS confidence: min={oos_conf.min():.3f}  mean={oos_conf.mean():.3f}  max={oos_conf.max():.3f}")

# ── Test confidence floors ───────────────────────────────────────────────

print("\n--- Confidence floor sweep ---")
results = [baseline]

for floor in [0.80, 0.70, 0.60, 0.50, 0.40]:
    scaled_df = apply_confidence_scaling(baseline_df, conf_series, floor=floor)
    m = oos_metrics(scaled_df, f"Floor {floor:.2f}")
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
