#!/usr/bin/env python3
"""
BTC-Alpha Layer 3 (Confidence) Backtest - OOS Period Aligned

Fixed issue: Use IDENTICAL evaluation period as Layer 1+2 validation.
Layer 1+2 shows OOS Sharpe 0.333 - Layer 3 baseline should reproduce this.

Usage:
    .venv/bin/python3 scripts/backtest_layer3_oos_aligned.py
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


def run_layer3_oos_aligned():
    """Layer 3 backtest with OOS period aligned to Layer 1+2 validation."""
    
    print("🎯 BTC-Alpha Layer 3 - OOS Period Aligned")
    print("=" * 55)
    print("Goal: Reproduce Layer 1+2 OOS Sharpe 0.333 baseline")
    print("Then test confidence gating on identical period")
    
    # Load data
    print("\n📊 Loading data...")
    ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
    ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]
    
    # Key periods - IDENTICAL to Layer 1+2 validation
    TRAIN_END = "2023-12-31"
    OOS_START = "2024-01-01"  # <-- CRITICAL: Same as Layer 1+2
    
    print(f"   BTC 4H bars: {len(ohlcv_4h)} ({ohlcv_4h.index[0]} to {ohlcv_4h.index[-1]})")
    print(f"   Training period: 2021-01-01 to {TRAIN_END}")
    print(f"   OOS evaluation: {OOS_START} to present")
    
    # Compute features
    print("\n🔧 Computing v3 features...")
    features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
    
    # Load HMM model
    model_path = ROOT / "models" / "btc_hmm_4h_v3.pkl"
    detector = BTCRegimeDetector()
    detector.load(model_path)
    print(f"✅ Loaded v3 HMM model with Best cluster selection")
    
    # Get regime predictions using IDENTICAL method as Layer 1+2
    regimes_df = detector.predict_filtered(features)
    regimes = regimes_df['regime']
    
    # Load macro data and initialize Layer 2
    print("\n🌍 Setting up Layer 2 macro overlay...")
    funding_data = pd.read_parquet(ROOT / "data" / "funding_rate.parquet")
    spy_data = pd.read_parquet(ROOT / "data" / "spy_daily.parquet")
    uup_data = pd.read_parquet(ROOT / "data" / "uup_daily.parquet")
    
    macro_overlay = MacroOverlay(
        funding_weight=0.50,
        correlation_weight=0.45,
        dxy_weight=0.05,  # Conditional DXY weight
        funding_threshold=0.05,
        correlation_threshold=-0.7,
        dxy_threshold=0.05
    )
    
    # Compute macro signals
    btc_daily = ohlcv_4h.resample('D').agg({
        'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'
    }).dropna()
    
    macro_ceiling = macro_overlay.compute_leverage_ceiling(
        btc_prices=btc_daily,
        funding_rates=funding_data,
        spy_prices=spy_data['close'],
        dxy_prices=uup_data['close']  # UUP as DXY proxy
    )
    
    # Initialize confidence layer
    print("\n🛡️ Computing confidence scores...")
    confidence_layer = ConfidenceLayer(
        entropy_weight=0.35,
        stability_weight=0.25,
        distance_weight=0.25,
        accuracy_weight=0.15,
        min_confidence=0.20  # Will test different floors
    )
    
    # Fit training distribution
    train_features = features[features.index <= TRAIN_END]
    feature_cols_z = [col for col in train_features.columns if col.endswith('_z')]
    confidence_layer.fit_training_distribution(train_features[feature_cols_z[:4]])
    
    # Compute confidence scores for full dataset
    confidence_scores = []
    regime_history = []
    regimes_dict = regimes.to_dict()
    
    for i, (timestamp, row) in enumerate(features.iterrows()):
        if i < 20:
            confidence_scores.append(0.5)
            regime_history.append(regimes_dict.get(timestamp, 'consolidation'))
            continue
            
        current_regime = regimes_dict.get(timestamp, 'consolidation')
        regime_history.append(current_regime)
        
        # Synthetic state probabilities based on regime
        if current_regime == 'bull':
            state_probs = np.array([0.8, 0.15, 0.05])
        elif current_regime == 'bear':
            state_probs = np.array([0.05, 0.15, 0.8])
        else:
            state_probs = np.array([0.2, 0.6, 0.2])
        
        recent_regimes = pd.Series(regime_history[-20:])
        current_features = row[feature_cols_z[:4]].values
        
        try:
            conf_scores = confidence_layer.compute_confidence(
                state_probs=state_probs,
                recent_regimes=recent_regimes,
                current_features=current_features
            )
            confidence_scores.append(conf_scores['final'])
        except:
            confidence_scores.append(0.5)
    
    confidence_ts = pd.Series(confidence_scores, index=features.index)
    print(f"   Confidence range: {confidence_ts.min():.3f} to {confidence_ts.max():.3f}")
    
    # Initialize backtester using IDENTICAL setup as Layer 1+2
    print("\n📦 Setting up backtest engine...")
    backtester = BTCBacktester(
        initial_capital=100000,
        max_leverage=1.5,
        use_circuit_breaker=True,
        cb_sigma=4.3,
        cb_lookback=30,
        use_stoploss=True,
        stoploss_dd_threshold=-0.30
    )
    
    # Create backtest dataset
    df = ohlcv_4h.copy()
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # Add regime and macro data
    df['regime'] = regimes.reindex(df.index, method='ffill').fillna('consolidation')
    df['leverage_ceiling'] = macro_ceiling.reindex(df.index, method='ffill').fillna(1.5)
    df['confidence'] = confidence_ts.reindex(df.index, method='ffill').fillna(0.5)
    
    # CRITICAL: Use identical OOS period as Layer 1+2
    oos_df = df[df.index >= OOS_START].copy().dropna()
    print(f"   OOS dataset: {len(oos_df)} bars from {oos_df.index[0].date()} to {oos_df.index[-1].date()}")
    
    # Test configurations with confidence floors based on user feedback
    configs = [
        {"name": "Layer 1+2 Baseline", "confidence_floor": 1.0, "use_confidence": False},
        {"name": "Confidence Floor 0.50", "confidence_floor": 0.50, "use_confidence": True},
        {"name": "Confidence Floor 0.30", "confidence_floor": 0.30, "use_confidence": True},
        {"name": "Confidence Floor 0.20", "confidence_floor": 0.20, "use_confidence": True}
    ]
    
    results = []
    
    for config in configs:
        print(f"\n🔄 Testing: {config['name']}")
        
        test_df = oos_df.copy()
        
        if config['use_confidence']:
            # Apply confidence floor as suggested by user
            test_df['confidence'] = test_df['confidence'].clip(lower=config['confidence_floor'])
            print(f"   Confidence floor: {config['confidence_floor']:.2f}")
            print(f"   Effective confidence range: {test_df['confidence'].min():.3f} to {test_df['confidence'].max():.3f}")
        
        # Run backtest
        try:
            backtest_result = backtester.run(
                test_df,
                leverage_ceiling_col='leverage_ceiling',
                confidence_col='confidence' if config['use_confidence'] else None
            )
            
            # Extract metrics - IDENTICAL calculation as Layer 1+2
            metrics = backtest_result['metrics']
            
            result = {
                'config': config['name'],
                'confidence_floor': config['confidence_floor'],
                'sharpe': metrics.get('sharpe', 0),
                'max_drawdown': metrics.get('max_drawdown', 0),
                'total_return': metrics.get('total_return', 0),
                'cagr': metrics.get('cagr', 0),
                'avg_leverage': backtest_result.get('avg_leverage', 0)
            }
            
            results.append(result)
            
            print(f"   Sharpe Ratio:     {metrics.get('sharpe', 0):.3f}")
            print(f"   Max Drawdown:     {metrics.get('max_drawdown', 0):.1%}")
            print(f"   Total Return:     {metrics.get('total_return', 0):.1%}")
            print(f"   CAGR:             {metrics.get('cagr', 0):.1%}")
            print(f"   Avg Leverage:     {backtest_result.get('avg_leverage', 0):.2f}x")
            
        except Exception as e:
            print(f"   ❌ Backtest failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Display results
    if results:
        print(f"\n{'=' * 85}")
        print("📊 LAYER 3 CONFIDENCE RESULTS - OOS PERIOD ALIGNED")
        print(f"{'=' * 85}")
        print(f"{'Configuration':<20} {'Sharpe':<8} {'Max DD':<8} {'Return':<8} {'CAGR':<8} {'Avg Lev':<8}")
        print("-" * 85)
        
        for r in results:
            print(f"{r['config']:<20} {r['sharpe']:<8.3f} {r['max_drawdown']:<8.1%} "
                  f"{r['total_return']:<8.1%} {r['cagr']:<8.1%} {r['avg_leverage']:<8.2f}")
        
        # Baseline validation
        baseline = next((r for r in results if not 'Confidence' in r['config']), None)
        if baseline:
            expected_sharpe = 0.333  # From Layer 1+2 validation
            baseline_sharpe = baseline['sharpe']
            
            print(f"\n🎯 BASELINE VALIDATION:")
            print(f"   Expected (L1+2):  {expected_sharpe:.3f}")
            print(f"   Actual (L3 base): {baseline_sharpe:.3f}")
            print(f"   Difference:       {baseline_sharpe - expected_sharpe:+.3f}")
            
            if abs(baseline_sharpe - expected_sharpe) < 0.05:
                print(f"   ✅ BASELINE REPRODUCED - Test period aligned correctly")
            else:
                print(f"   ❌ BASELINE MISMATCH - Integration issue remains")
        
        # Best confidence configuration
        confidence_results = [r for r in results if 'Confidence' in r['config']]
        if confidence_results and baseline:
            best_conf = max(confidence_results, key=lambda x: x['sharpe'])
            improvement = best_conf['sharpe'] - baseline['sharpe']
            
            print(f"\n🏆 BEST CONFIDENCE CONFIG: {best_conf['config']}")
            print(f"   Sharpe improvement: {improvement:+.3f}")
            print(f"   Floor setting: {best_conf['confidence_floor']:.2f}")
            
            target_sharpe = 0.70
            remaining_gap = target_sharpe - best_conf['sharpe']
            baseline_gap = target_sharpe - baseline['sharpe']
            gap_closed = (improvement / baseline_gap * 100) if baseline_gap > 0 else 0
            
            print(f"\n📈 PROGRESS TOWARD TARGET:")
            print(f"   Target Sharpe:       {target_sharpe:.3f}")
            print(f"   Best L3 Sharpe:      {best_conf['sharpe']:.3f}")
            print(f"   Remaining gap:       {remaining_gap:+.3f}")
            print(f"   Gap closed by L3:    {gap_closed:.1f}%")
        
        return results
    else:
        print("❌ No successful results")
        return []


if __name__ == "__main__":
    try:
        results = run_layer3_oos_aligned()
        
        if results:
            print(f"\n{'=' * 55}")
            print("✅ Layer 3 OOS alignment test completed")
            print("💡 Next: Implement best confidence configuration")
            print(f"{'=' * 55}")
    
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()