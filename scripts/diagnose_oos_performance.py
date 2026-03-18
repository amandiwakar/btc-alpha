#!/usr/bin/env python3
"""Diagnose why OOS performance is much lower than expected."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from btc_alpha.data.features import compute_features
from btc_alpha.regime.hmm import BTCRegimeDetector

def diagnose_oos_performance():
    """Check regime distribution and BTC performance in OOS period."""
    
    print("🔍 Diagnosing OOS Performance Issue")
    print("=" * 50)
    
    # Load data
    ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
    ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]
    
    # Check BTC performance by period
    periods = [
        ("Training", "2021-01-01", "2023-12-31"),
        ("OOS", "2024-01-01", "2026-03-12"),
        ("Recent", "2025-01-01", "2026-03-12")
    ]
    
    print("📈 BTC PERFORMANCE BY PERIOD:")
    for name, start, end in periods:
        period_data = ohlcv_4h[(ohlcv_4h.index >= start) & (ohlcv_4h.index <= end)]
        if len(period_data) > 0:
            start_price = period_data['close'].iloc[0]
            end_price = period_data['close'].iloc[-1]
            total_return = (end_price / start_price - 1) * 100
            annualized_return = ((end_price / start_price) ** (365.25 / (period_data.index[-1] - period_data.index[0]).days) - 1) * 100
            print(f"  {name:<10}: {start_price:>8.0f} → {end_price:>8.0f} ({total_return:+6.1f}% total, {annualized_return:+6.1f}% annualized)")
    
    # Load model and get regimes
    model_path = ROOT / "models" / "btc_hmm_4h_v3.pkl"
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        return
        
    detector = BTCRegimeDetector()
    detector.load(model_path)
    
    # Compute features and regimes
    features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
    regimes_df = detector.predict_filtered(features)
    regimes = regimes_df['regime']
    
    print(f"\n📊 REGIME DISTRIBUTION BY PERIOD:")
    for name, start, end in periods:
        period_regimes = regimes[(regimes.index >= start) & (regimes.index <= end)]
        if len(period_regimes) > 0:
            regime_dist = period_regimes.value_counts()
            total = len(period_regimes)
            print(f"  {name:<10} ({total:>4} bars):")
            for regime in ['bull', 'consolidation', 'bear']:
                count = regime_dist.get(regime, 0)
                pct = count / total * 100
                print(f"    {regime:<13}: {count:>4} bars ({pct:>5.1f}%)")
    
    # Check leverage mapping effectiveness
    print(f"\n⚙️ LEVERAGE ANALYSIS:")
    oos_regimes = regimes[regimes.index >= "2024-01-01"]
    oos_returns = ohlcv_4h[ohlcv_4h.index >= "2024-01-01"]['close'].pct_change().dropna()
    
    # Align regimes with returns
    aligned_data = pd.DataFrame({
        'regime': oos_regimes,
        'return': oos_returns
    }).dropna()
    
    leverage_map = {'bull': 1.5, 'consolidation': 0.375, 'bear': 0.0}
    
    print("  Regime performance in OOS:")
    for regime in ['bull', 'consolidation', 'bear']:
        regime_data = aligned_data[aligned_data['regime'] == regime]
        if len(regime_data) > 0:
            avg_return = regime_data['return'].mean() * 100
            std_return = regime_data['return'].std() * 100
            sharpe = avg_return / std_return if std_return > 0 else 0
            leverage = leverage_map[regime]
            leveraged_return = avg_return * leverage
            print(f"    {regime:<13}: {avg_return:+6.2f}% avg return, {sharpe:+6.2f} Sharpe, {leverage:>4.1f}x lev → {leveraged_return:+6.2f}% leveraged")
    
    # Check if bear regime is dominating and killing performance
    bear_pct = (oos_regimes == 'bear').mean() * 100
    if bear_pct > 50:
        print(f"\n🚨 ISSUE IDENTIFIED: {bear_pct:.1f}% bear regime in OOS period!")
        print(f"   This severely limits leverage and returns")
        print(f"   Consider if model is too conservative for recent market conditions")
    
    # Check recent period specifically
    recent_regimes = regimes[regimes.index >= "2025-01-01"]
    recent_bear_pct = (recent_regimes == 'bear').mean() * 100
    if recent_bear_pct > 70:
        print(f"\n⚠️ RECENT PERIOD: {recent_bear_pct:.1f}% bear regime in 2025-2026!")
        print(f"   Model may be missing recent bull market")

if __name__ == "__main__":
    diagnose_oos_performance()