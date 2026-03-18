#!/usr/bin/env python3
"""Debug Layer 3 integration issue - why no trades are executing."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from btc_alpha.data.features import compute_features
from btc_alpha.regime.hmm import BTCRegimeDetector

def debug_regime_predictions():
    """Check what regimes are being predicted in OOS period."""
    
    print("🔍 Debugging Layer 3 Integration Issue")
    print("=" * 50)
    
    # Load data
    ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
    ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]
    print(f"BTC 4H bars: {len(ohlcv_4h)}")
    
    # Compute features
    features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
    print(f"Feature bars: {len(features)}")
    
    # Load model
    model_path = ROOT / "models" / "btc_hmm_4h_v3.pkl"
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    detector = BTCRegimeDetector()
    detector.load(model_path)
    print(f"✅ Loaded model: {model_path}")
    
    # Get predictions
    regimes = detector.predict_filtered(features)
    print(f"Regime predictions shape: {regimes.shape}")
    print(f"Regime type: {type(regimes)}")
    
    # Handle DataFrame vs Series
    if isinstance(regimes, pd.DataFrame):
        regimes = regimes.iloc[:, 0]
    
    # Check OOS period specifically
    OOS_START = "2024-01-01"
    oos_regimes = regimes[regimes.index >= OOS_START]
    
    print(f"\n📊 OOS REGIME ANALYSIS ({OOS_START} to present):")
    print(f"Total OOS bars: {len(oos_regimes)}")
    print("Regime distribution:")
    regime_counts = oos_regimes.value_counts()
    for regime, count in regime_counts.items():
        pct = count / len(oos_regimes) * 100
        print(f"  {regime}: {count} bars ({pct:.1f}%)")
    
    # Check recent regimes (last 100 bars)
    print(f"\n📅 RECENT REGIMES (last 100 bars):")
    recent_regimes = oos_regimes.tail(100)
    recent_counts = recent_regimes.value_counts()
    for regime, count in recent_counts.items():
        pct = count / len(recent_regimes) * 100
        print(f"  {regime}: {count} bars ({pct:.1f}%)")
    
    # Show actual leverage mapping
    print(f"\n⚙️ LEVERAGE MAPPING:")
    print(f"  bull regime → 1.0 * 1.5 = 1.5x max leverage")
    print(f"  consolidation regime → 0.25 * 1.5 = 0.375x leverage")
    print(f"  bear regime → 0.0 * 1.5 = 0.0x leverage")
    
    # Sample recent predictions
    print(f"\n🎯 SAMPLE RECENT PREDICTIONS:")
    sample_data = ohlcv_4h[ohlcv_4h.index >= "2026-03-01"].copy()
    sample_regimes = oos_regimes[oos_regimes.index >= "2026-03-01"]
    
    for i, (timestamp, regime) in enumerate(sample_regimes.tail(10).items()):
        price = sample_data.loc[timestamp, 'close'] if timestamp in sample_data.index else "N/A"
        base_leverage = {"bull": 1.5, "consolidation": 0.375, "bear": 0.0}.get(regime, 0.0)
        print(f"  {timestamp.strftime('%m-%d %H:%M')} | {regime:>13} | BTC ${price:>8.0f} | {base_leverage:.3f}x leverage")
    
    # Check if all regimes are 'bear'
    if len(regime_counts) == 1 and 'bear' in regime_counts:
        print(f"\n🚨 FOUND THE ISSUE: All OOS predictions are 'bear' regime!")
        print(f"   This gives 0.0x leverage for all periods → no trades")
        print(f"   Check if model is too conservative or data has issues")
        
        # Check BTC price trend in OOS
        oos_prices = ohlcv_4h[ohlcv_4h.index >= OOS_START]['close']
        oos_return = (oos_prices.iloc[-1] / oos_prices.iloc[0] - 1) * 100
        print(f"   OOS BTC return: {oos_return:+.1f}% ({oos_prices.iloc[0]:.0f} → {oos_prices.iloc[-1]:.0f})")
        
        if oos_return > 0:
            print(f"   BTC was actually UP {oos_return:.1f}% but model predicted bear throughout!")
            print(f"   Model may be overtrained on 2022 bear market")
    
    elif regime_counts.get('bear', 0) / len(oos_regimes) > 0.8:
        bear_pct = regime_counts.get('bear', 0) / len(oos_regimes) * 100
        print(f"\n⚠️ LIKELY ISSUE: {bear_pct:.1f}% bear predictions in OOS period")
        print(f"   This severely limits leverage → very low returns")
        print(f"   Model may be too conservative for recent market conditions")
    
    return regime_counts, oos_regimes

if __name__ == "__main__":
    debug_regime_predictions()