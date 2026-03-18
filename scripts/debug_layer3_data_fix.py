#!/usr/bin/env python3
"""
Debug Layer 3 Data Structure Issue - FIXED

The issue was trying to extract 'close' columns upfront instead of 
passing full DataFrames to macro.compute_signals() as expected.

This version uses IDENTICAL data handling as backtest_layer2.py.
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


def run_debug_layer3():
    """Debug and fix data structure issue, then test Layer 3."""
    
    print("🔧 Debugging Layer 3 Data Structure Issue")
    print("=" * 50)
    
    # Load data - IDENTICAL to working backtest_layer2.py
    print("\n📊 Loading data...")
    ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
    ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]
    
    # FIXED: Load full DataFrames, not just 'close' columns
    funding = pd.read_parquet(ROOT / "data" / "funding_rate.parquet")
    spy = pd.read_parquet(ROOT / "data" / "spy_daily.parquet")  # Full DataFrame
    uup = pd.read_parquet(ROOT / "data" / "uup_daily.parquet")  # Full DataFrame
    
    print(f"   BTC 4H: {len(ohlcv_4h)} bars")
    print(f"   Funding: {len(funding)} records")
    print(f"   SPY: {len(spy)} days")
    print(f"   UUP: {len(uup)} days")
    
    # Resample to daily - IDENTICAL
    btc_daily = ohlcv_4h.resample("1D").agg({
        "open": "first", "high": "max", "low": "min", 
        "close": "last", "volume": "sum"
    }).dropna()
    print(f"   BTC daily: {len(btc_daily)} days")
    
    TRAIN_END = "2023-12-31"
    
    # Compute features - IDENTICAL  
    print("\n🔧 Computing features...")
    features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
    
    # Scale features - IDENTICAL
    train_feat = features[features.index <= TRAIN_END]
    feat_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
    train_means = train_feat[feat_cols].mean()
    train_stds = train_feat[feat_cols].std()
    for col in feat_cols:
        features[f"{col}_z"] = (features[col] - train_means[col]) / train_stds[col]
    
    # Train HMM - IDENTICAL
    print("\n🎯 Training HMM...")
    detector = BTCRegimeDetector()
    train_result = detector.train(
        features[features.index <= TRAIN_END],
        n_states=3, use_4_features=True, force_n_states=True,
    )
    print(f"✅ HMM trained: {train_result['state_labels']}")
    
    # Get regime predictions - IDENTICAL
    print("\n📈 Getting regime predictions...")
    pred = detector.predict_filtered(
        features,
        risk_on_threshold=0.95, risk_on_bars=3,
        risk_off_threshold=0.70, risk_off_bars=1,
        neutral_threshold=0.85, neutral_bars=2,
        min_hold_bars=18, crash_threshold=0.95,
    )
    pred["high"] = ohlcv_4h.loc[pred.index, "high"]
    pred["low"] = ohlcv_4h.loc[pred.index, "low"]
    
    print(f"   Predictions: {len(pred)} bars")
    
    # Test macro overlay - this is where the error was happening
    print("\n🌍 Testing macro overlay...")
    try:
        macro = MacroOverlay()
        # FIXED: Pass full DataFrames, not Series
        macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
        print(f"✅ Macro signals computed: {len(macro_signals)} daily observations")
        print(f"   Range: {macro_signals.index[0].date()} to {macro_signals.index[-1].date()}")
        
        daily_ceiling = macro_signals["leverage_ceiling"]
        print(f"   Leverage ceiling range: {daily_ceiling.min():.2f}x to {daily_ceiling.max():.2f}x")
        
    except Exception as e:
        print(f"❌ Macro overlay still failing: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Run baseline backtest - IDENTICAL to Layer 1+2
    print("\n📦 Running baseline backtest...")
    try:
        bt = BTCBacktester(
            funding_cost_daily=0.0001, 
            cb_sigma=4.3, 
            cb_lookback=180, 
            cb_parkinson_lookback=30
        )
        
        result_baseline = bt.run(
            pred, use_circuit_breaker=True, use_portfolio_stoploss=True,
            stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30,
            leverage_ceiling=daily_ceiling,
        )
        
        # Calculate OOS metrics (2024-01-01+) - IDENTICAL
        baseline_equity = result_baseline["equity"]
        oos_equity = baseline_equity[baseline_equity.index >= "2024-01-01"]
        
        if len(oos_equity) > 1:
            oos_total_return = (oos_equity.iloc[-1] / oos_equity.iloc[0] - 1)
            oos_returns = oos_equity.pct_change().dropna()
            oos_sharpe = oos_returns.mean() / oos_returns.std() * np.sqrt(365) if len(oos_returns) > 1 and oos_returns.std() > 0 else 0
            
            oos_rolling_max = oos_equity.expanding().max()
            oos_drawdowns = (oos_equity - oos_rolling_max) / oos_rolling_max
            oos_max_dd = oos_drawdowns.min()
            
            print(f"✅ Baseline backtest successful:")
            print(f"   OOS Sharpe: {oos_sharpe:.3f}")
            print(f"   OOS Return: {oos_total_return:.1%}")
            print(f"   OOS Max DD: {oos_max_dd:.1%}")
            
            # Validation against expected result
            expected_sharpe = 0.333
            diff = abs(oos_sharpe - expected_sharpe)
            
            if diff < 0.05:
                print(f"🎯 BASELINE VALIDATION: ✅ PASSED")
                print(f"   Expected: {expected_sharpe:.3f}")
                print(f"   Actual:   {oos_sharpe:.3f}")
                print(f"   Diff:     {diff:.3f} (within tolerance)")
                baseline_validated = True
            else:
                print(f"⚠️ BASELINE VALIDATION: ❌ FAILED")
                print(f"   Expected: {expected_sharpe:.3f}")
                print(f"   Actual:   {oos_sharpe:.3f}")
                print(f"   Diff:     {diff:.3f} (outside tolerance)")
                baseline_validated = False
            
            return {
                'baseline_validated': baseline_validated,
                'oos_sharpe': oos_sharpe,
                'oos_return': oos_total_return,
                'oos_max_dd': oos_max_dd,
                'data_structures_fixed': True
            }
            
        else:
            print(f"❌ Insufficient OOS data for metrics")
            return None
            
    except Exception as e:
        print(f"❌ Backtest failed: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    print("🔧 BTC-Alpha Layer 3 Data Structure Debug")
    print("Goal: Fix pandas data handling and validate baseline")
    
    try:
        result = run_debug_layer3()
        
        if result:
            print(f"\n{'=' * 50}")
            print("📊 DEBUG RESULTS:")
            print(f"   Data structures fixed: {result['data_structures_fixed']}")
            print(f"   Baseline validated: {result['baseline_validated']}")
            print(f"   OOS Sharpe: {result['oos_sharpe']:.3f}")
            
            if result['baseline_validated']:
                print("\n✅ SUCCESS: Ready for Layer 3 confidence implementation")
                print("💡 Next: Add confidence gating with floor 0.5")
            else:
                print("\n⚠️ PARTIAL SUCCESS: Data fixed but baseline mismatch")
                print("💭 May need to investigate parameter differences")
            
            print(f"{'=' * 50}")
        else:
            print("\n❌ DEBUG FAILED: Unable to fix data structure issues")
    
    except Exception as e:
        print(f"\n💥 CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()