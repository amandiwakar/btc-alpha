#!/usr/bin/env python3
"""
Test Confidence Layer Integration

Test the Layer 3 confidence gating system with the existing
BTC-Alpha HMM + Macro Overlay to see potential improvements.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from btc_alpha.regime.confidence_layer import ConfidenceLayer
from btc_alpha.regime.hmm import BTCRegimeDetector
from btc_alpha.regime.macro_overlay import MacroOverlay
from btc_alpha.backtest.engine import BTCBacktester


def load_data():
    """Load BTC data and Layer 2 data."""
    data_path = PROJECT_ROOT / "data" / "btc_4h.parquet"
    if not data_path.exists():
        print(f"❌ Data file not found: {data_path}")
        print("Run scripts/fetch_4h_data.py first")
        sys.exit(1)
        
    df = pd.read_parquet(data_path)
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Load Layer 2 data  
    funding_path = PROJECT_ROOT / "data" / "funding_rate.parquet"
    spy_path = PROJECT_ROOT / "data" / "spy_daily.parquet" 
    uup_path = PROJECT_ROOT / "data" / "uup_daily.parquet"
    
    layer2_data = {}
    if funding_path.exists():
        layer2_data['funding'] = pd.read_parquet(funding_path)
    if spy_path.exists():
        layer2_data['spy'] = pd.read_parquet(spy_path)
    if uup_path.exists():
        layer2_data['uup'] = pd.read_parquet(uup_path)
        
    return df, layer2_data


def test_confidence_layer():
    """Test confidence layer integration with existing system."""
    
    print("🧪 BTC-Alpha Layer 3 (Confidence) Integration Test")
    print("=" * 60)
    
    # Load data
    print("📊 Loading data...")
    df, layer2_data = load_data()
    
    # Initialize systems
    print("⚙️ Initializing regime detector...")
    regime_detector = BTCRegimeDetector()
    
    # Split data for training (2021-2023) and testing
    train_end = '2023-12-31'
    train_mask = df['timestamp'] <= train_end
    train_df = df[train_mask].copy()
    test_df = df[~train_mask].copy()
    
    print(f"Training period: {train_df['timestamp'].min().date()} to {train_df['timestamp'].max().date()}")
    print(f"Testing period: {test_df['timestamp'].min().date()} to {test_df['timestamp'].max().date()}")
    
    # Load or compute features
    print("🔧 Computing features...")
    from btc_alpha.data.features import compute_features
    features = compute_features(df.set_index('timestamp'), interval="4h", include_asymmetry=True, window_preset="v3")
    
    # Train HMM
    print("🎯 Training HMM regime detector...")
    train_features = features[features.index <= train_end]
    train_result = regime_detector.train(
        train_features,
        n_states=3, 
        use_4_features=True,  # Use v3 feature set
        force_n_states=True,
        random_state=42
    )
    print(f"  Trained states: {train_result['state_labels']}")
    
    # Get regime predictions for full dataset
    print("📈 Generating regime predictions...")
    regimes = regime_detector.predict_filtered(features)
    
    # Initialize macro overlay
    print("🌍 Initializing macro overlay...")
    macro_overlay = MacroOverlay()
    
    # Initialize confidence layer
    print("🛡️ Initializing confidence layer...")
    confidence_layer = ConfidenceLayer(
        entropy_weight=0.35,     # Model uncertainty
        stability_weight=0.25,   # Regime churn 
        distance_weight=0.25,    # Feature extrapolation
        accuracy_weight=0.15,    # Recent performance
        min_confidence=0.20      # Floor at 20%
    )
    
    # Fit training distribution for feature distance
    training_features = train_df[regime_detector.feature_cols].dropna()
    confidence_layer.fit_training_distribution(training_features)
    
    # Test different confidence configurations
    configs = [
        {"name": "Baseline (no confidence)", "use_confidence": False},
        {"name": "Conservative (min_conf=0.4)", "use_confidence": True, "min_conf": 0.4},
        {"name": "Moderate (min_conf=0.3)", "use_confidence": True, "min_conf": 0.3}, 
        {"name": "Aggressive (min_conf=0.2)", "use_confidence": True, "min_conf": 0.2}
    ]
    
    results = []
    
    for config in configs:
        print(f"\n🔄 Testing: {config['name']}")
        
        if config['use_confidence']:
            confidence_layer.min_confidence = config['min_conf']
            
        # Run backtest with confidence layer
        backtest_engine = BTCBacktester(
            regime_detector=regime_detector,
            macro_overlay=macro_overlay if layer2_data else None,
            confidence_layer=confidence_layer if config['use_confidence'] else None,
            initial_capital=100000,
            max_leverage=1.5,
            transaction_cost=0.001,
            stop_loss_pct=0.30
        )
        
        # Run backtest
        result = backtest_engine.run(df, start_date='2024-01-01')
        
        # Calculate metrics
        returns = result['portfolio_value'].pct_change().dropna()
        sharpe = returns.mean() / returns.std() * np.sqrt(365*6) if returns.std() > 0 else 0  # 4H bars
        max_dd = (result['portfolio_value'] / result['portfolio_value'].cummax() - 1).min()
        total_return = (result['portfolio_value'].iloc[-1] / result['portfolio_value'].iloc[0] - 1)
        
        result_summary = {
            'config': config['name'],
            'sharpe': sharpe,
            'max_drawdown': max_dd,
            'total_return': total_return,
            'final_value': result['portfolio_value'].iloc[-1],
            'avg_leverage': result['leverage'].mean()
        }
        
        results.append(result_summary)
        
        print(f"   Sharpe Ratio:    {sharpe:.3f}")
        print(f"   Max Drawdown:    {max_dd:.1%}")
        print(f"   Total Return:    {total_return:.1%}")
        print(f"   Avg Leverage:    {result['avg_leverage']:.2f}x")
    
    # Display results table
    print(f"\n{'=' * 80}")
    print("📊 CONFIDENCE LAYER PERFORMANCE COMPARISON")
    print(f"{'=' * 80}")
    print(f"{'Configuration':<25} {'Sharpe':<8} {'Max DD':<8} {'Return':<8} {'Avg Lev':<8}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['config']:<25} {r['sharpe']:<8.3f} {r['max_drawdown']:<8.1%} "
              f"{r['total_return']:<8.1%} {r['avg_leverage']:<8.2f}")
    
    # Find best configuration
    best_config = max(results, key=lambda x: x['sharpe'])
    baseline = results[0]  # First is baseline
    
    print(f"\n🏆 BEST CONFIGURATION: {best_config['config']}")
    print(f"   Sharpe improvement: {best_config['sharpe'] - baseline['sharpe']:+.3f}")
    print(f"   DD improvement:     {best_config['max_drawdown'] - baseline['max_drawdown']:+.1%}")
    
    # Gap analysis
    target_sharpe = 0.70
    current_gap = target_sharpe - best_config['sharpe']
    
    print(f"\n📈 GAP TO TARGET:")
    print(f"   Current best Sharpe: {best_config['sharpe']:.3f}")
    print(f"   Target Sharpe:       {target_sharpe:.3f}")
    print(f"   Remaining gap:       {current_gap:+.3f}")
    
    if current_gap > 0:
        print(f"   Gap closed by L3:    {(baseline['sharpe'] - best_config['sharpe']) / current_gap:.1%}")
    
    return results, best_config


def analyze_confidence_behavior():
    """Analyze when confidence layer reduces leverage."""
    
    print(f"\n{'=' * 60}")
    print("🔍 CONFIDENCE BEHAVIOR ANALYSIS")
    print(f"{'=' * 60}")
    
    # This would require running through the backtest with confidence logging
    # For now, just demonstrate the concept
    
    print("Key periods where confidence gating should help:")
    print("📅 May 2021:     Luna crash - high volatility, model uncertainty")
    print("📅 Nov 2022:     FTX collapse - rapid regime transitions")  
    print("📅 Mar 2023:     Banking crisis - feature extrapolation")
    print("📅 Aug 2024:     Carry unwind - Japanese yen volatility spillover")
    print("📅 Nov 2025:     Recent drawdown - rolling accuracy degradation")
    
    print("\nConfidence components should trigger:")
    print("🔹 Posterior entropy:  During rapid bull/bear transitions")
    print("🔹 Regime stability:   When model flips frequently") 
    print("🔹 Feature distance:   During unprecedented volatility")
    print("🔹 Rolling accuracy:   After prediction errors")
    

if __name__ == "__main__":
    try:
        results, best_config = test_confidence_layer()
        analyze_confidence_behavior()
        
        print(f"\n{'=' * 60}")
        print("✅ Layer 3 integration test completed successfully")
        print("🚀 Next step: Implement best configuration in full backtest")
        print(f"{'=' * 60}")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)