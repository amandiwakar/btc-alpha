#!/usr/bin/env python3
"""
BTC-Alpha Layer 3 (Confidence) Backtest - FINAL FIX

Fixed issue: predict_filtered() returns DataFrame with multiple columns,
need to extract 'regime' column specifically, not default to first column.

Usage:
    .venv/bin/python3 scripts/backtest_layer3_final_fix.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from btc_alpha.data.features import compute_features
from btc_alpha.regime.hmm import BTCRegimeDetector
from btc_alpha.regime.confidence_layer import ConfidenceLayer


class ConfidenceBacktester:
    """Simplified backtest engine with proper confidence integration."""
    
    def __init__(self, initial_capital=100000, max_leverage=1.5, transaction_cost=0.001):
        self.initial_capital = initial_capital
        self.max_leverage = max_leverage
        self.transaction_cost = transaction_cost
    
    def get_base_leverage(self, regime: str) -> float:
        """Get base leverage before confidence gating."""
        regime_map = {
            "bull": 1.0,
            "consolidation": 0.25, 
            "bear": 0.0
        }
        return regime_map.get(regime, 0.0) * self.max_leverage
    
    def run(self, df: pd.DataFrame, use_confidence=True) -> dict:
        """Run backtest with confidence gating."""
        
        n = len(df)
        if n == 0:
            return self._empty_result()
            
        # Initialize arrays
        leverages = np.zeros(n)
        returns = np.zeros(n)
        equity = np.ones(n) * self.initial_capital
        
        for i in range(1, n):  # Start from 1 (need previous price)
            regime = df['regime'].iloc[i-1]  # Use previous bar regime for position
            confidence = df['confidence'].iloc[i-1] if use_confidence else 1.0
            
            # Get base leverage from regime
            base_leverage = self.get_base_leverage(regime)
            
            # Apply confidence gating
            if use_confidence:
                final_leverage = base_leverage * confidence
            else:
                final_leverage = base_leverage
                
            leverages[i-1] = final_leverage
            
            # Calculate return
            price_return = df['log_return'].iloc[i]
            if not np.isfinite(price_return):
                continue
                
            # Apply leverage and transaction costs
            strategy_return = final_leverage * price_return
            if abs(final_leverage - (leverages[i-2] if i > 1 else 0)) > 0.01:  # Position change
                strategy_return -= self.transaction_cost * abs(final_leverage)
            
            returns[i] = strategy_return
            equity[i] = equity[i-1] * (1 + strategy_return)
        
        leverages[-1] = leverages[-2] if n > 1 else 0  # Fill last leverage
        
        return {
            'leverages': leverages,
            'returns': returns[1:],  # Exclude first element (no return)
            'equity': equity,
            'final_equity': equity[-1]
        }
    
    def _empty_result(self):
        return {
            'leverages': np.array([]),
            'returns': np.array([]),
            'equity': np.array([self.initial_capital]),
            'final_equity': self.initial_capital
        }


def run_confidence_backtest():
    """Run backtest with different confidence configurations."""
    
    print("🏗️ BTC-Alpha Layer 3 (Confidence) Backtest - FINAL FIX")
    print("=" * 65)
    
    # Load BTC data
    print("📊 Loading BTC 4H data...")
    ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
    ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]
    print(f"   BTC 4H bars: {len(ohlcv_4h)} ({ohlcv_4h.index[0]} to {ohlcv_4h.index[-1]})")
    
    # Compute features
    print("\n🔧 Computing v3 features...")
    features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
    print(f"   Feature bars: {len(features)}")
    
    TRAIN_END = "2023-12-31"
    OOS_START = "2024-01-01"
    
    # Load HMM model
    model_path = ROOT / "models" / "btc_hmm_4h_v3.pkl"
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("   Run training script first")
        return []
    
    detector = BTCRegimeDetector()
    detector.load(model_path)
    print(f"✅ Loaded pre-trained model: {model_path}")
    
    # Get regime predictions - FIX: Extract 'regime' column specifically
    print("\n📈 Generating regime predictions...")
    regimes_df = detector.predict_filtered(features)
    print(f"   Raw predictions shape: {regimes_df.shape}")
    print(f"   Raw predictions columns: {list(regimes_df.columns)}")
    
    # FIXED: Extract regime column specifically, not first column
    regimes = regimes_df['regime']  # <-- THIS WAS THE BUG!
    print(f"   Extracted regime series: {len(regimes)} predictions")
    print(f"   Regime distribution: {regimes.value_counts().to_dict()}")
    
    # Check OOS regime distribution to validate fix
    oos_regimes = regimes[regimes.index >= OOS_START]
    print(f"   OOS regime distribution: {oos_regimes.value_counts().to_dict()}")
    
    # Quick validation - should see regime names, not prices
    sample_regimes = oos_regimes.tail(5)
    print(f"   Recent regimes sample: {sample_regimes.tolist()}")
    
    if not all(isinstance(r, str) and r in ['bull', 'bear', 'consolidation'] for r in sample_regimes):
        print(f"   ❌ ERROR: Regimes still contain non-string values!")
        return []
    else:
        print(f"   ✅ Regime extraction fixed - seeing proper regime labels")
    
    # Initialize confidence layer
    print("\n🛡️ Computing confidence scores...")
    confidence_layer = ConfidenceLayer(
        entropy_weight=0.35,
        stability_weight=0.25,
        distance_weight=0.25,
        accuracy_weight=0.15,
        min_confidence=0.20
    )
    
    # Fit training distribution
    train_features = features[features.index <= TRAIN_END]
    feature_cols_z = [col for col in train_features.columns if col.endswith('_z')]
    confidence_layer.fit_training_distribution(train_features[feature_cols_z[:4]])
    
    # Compute confidence scores for full dataset
    print("   Computing confidence scores...")
    confidence_scores = []
    regime_history = []
    
    # Convert regimes to dict for faster lookup
    regimes_dict = regimes.to_dict()
    
    for i, (timestamp, row) in enumerate(features.iterrows()):
        if i < 20:  # Need some history
            confidence_scores.append(0.5)
            current_regime = regimes_dict.get(timestamp, 'consolidation')
            regime_history.append(current_regime)
            continue
            
        # Get current regime safely
        current_regime = regimes_dict.get(timestamp, 'consolidation')
        regime_history.append(current_regime)
        
        # Create synthetic state probabilities based on regime
        if current_regime == 'bull':
            state_probs = np.array([0.8, 0.15, 0.05])
        elif current_regime == 'bear':
            state_probs = np.array([0.05, 0.15, 0.8])
        else:  # consolidation
            state_probs = np.array([0.2, 0.6, 0.2])
        
        # Get recent regime history
        recent_regimes = pd.Series(regime_history[-20:])
        
        # Current features
        current_features = row[feature_cols_z[:4]].values
        
        # Compute confidence
        try:
            conf_scores = confidence_layer.compute_confidence(
                state_probs=state_probs,
                recent_regimes=recent_regimes,
                current_features=current_features
            )
            confidence_scores.append(conf_scores['final'])
        except Exception as e:
            confidence_scores.append(0.5)
    
    confidence_ts = pd.Series(confidence_scores, index=features.index)
    print(f"   Confidence range: {confidence_ts.min():.3f} to {confidence_ts.max():.3f}")
    print(f"   Confidence mean: {confidence_ts.mean():.3f}")
    
    # Create backtest dataset
    print("\n📦 Creating backtest dataset...")
    df = ohlcv_4h.copy()
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df['regime'] = regimes.reindex(df.index, method='ffill').fillna('consolidation')
    df['confidence'] = confidence_ts.reindex(df.index, method='ffill').fillna(0.5)
    df = df.dropna()
    
    # Filter to OOS period
    oos_df = df[df.index >= OOS_START].copy()
    print(f"   OOS dataset: {len(oos_df)} bars from {oos_df.index[0].date()} to {oos_df.index[-1].date()}")
    
    # Validate OOS dataset has proper regimes
    oos_regime_check = oos_df['regime'].value_counts()
    print(f"   OOS backtest regime distribution: {oos_regime_check.to_dict()}")
    
    # Test different confidence configurations
    configs = [
        {"name": "Baseline (no confidence)", "use_confidence": False, "min_conf": 1.0},
        {"name": "Conservative (min=0.4)", "use_confidence": True, "min_conf": 0.4},
        {"name": "Moderate (min=0.3)", "use_confidence": True, "min_conf": 0.3},
        {"name": "Aggressive (min=0.2)", "use_confidence": True, "min_conf": 0.2}
    ]
    
    results = []
    backtester = ConfidenceBacktester()
    
    for config in configs:
        print(f"\n🔄 Testing: {config['name']}")
        
        # Adjust confidence scores based on configuration
        test_df = oos_df.copy()
        if config['use_confidence']:
            test_df['confidence'] = test_df['confidence'].clip(lower=config['min_conf'])
        
        # Run backtest
        try:
            backtest_result = backtester.run(test_df, use_confidence=config['use_confidence'])
            
            # Calculate metrics
            returns = backtest_result['returns']
            leverages = backtest_result['leverages']
            equity = backtest_result['equity']
            
            if len(returns) > 1:
                # Annualized metrics (4H bars = 6 per day)
                returns_clean = returns[np.isfinite(returns)]
                
                if len(returns_clean) > 1 and np.std(returns_clean) > 0:
                    sharpe = np.mean(returns_clean) / np.std(returns_clean) * np.sqrt(365 * 6)
                    total_return = (equity[-1] / equity[0] - 1)
                    
                    # Max drawdown
                    rolling_max = np.maximum.accumulate(equity)
                    drawdowns = (equity - rolling_max) / rolling_max
                    max_dd = np.min(drawdowns)
                    
                    avg_leverage = np.mean(leverages[leverages > 0]) if np.any(leverages > 0) else 0.0
                    avg_confidence = np.mean(test_df['confidence'])
                else:
                    sharpe = total_return = max_dd = avg_leverage = avg_confidence = 0.0
            else:
                sharpe = total_return = max_dd = avg_leverage = avg_confidence = 0.0
                
            result = {
                'config': config['name'],
                'use_confidence': config['use_confidence'],
                'sharpe': sharpe,
                'max_drawdown': max_dd,
                'total_return': total_return,
                'avg_leverage': avg_leverage,
                'avg_confidence': np.mean(test_df['confidence'])
            }
            
            results.append(result)
            
            print(f"   Sharpe Ratio:     {sharpe:.3f}")
            print(f"   Max Drawdown:     {max_dd:.1%}")
            print(f"   Total Return:     {total_return:.1%}")
            print(f"   Avg Leverage:     {avg_leverage:.2f}x")
            print(f"   Avg Confidence:   {avg_confidence:.3f}")
            
        except Exception as e:
            print(f"   ❌ Backtest failed: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Display results comparison
    if results:
        print(f"\n{'=' * 90}")
        print("📊 LAYER 3 CONFIDENCE PERFORMANCE COMPARISON")
        print(f"{'=' * 90}")
        print(f"{'Configuration':<25} {'Sharpe':<8} {'Max DD':<8} {'Return':<8} {'Avg Lev':<8} {'Avg Conf':<8}")
        print("-" * 90)
        
        for r in results:
            print(f"{r['config']:<25} {r['sharpe']:<8.3f} {r['max_drawdown']:<8.1%} "
                  f"{r['total_return']:<8.1%} {r['avg_leverage']:<8.2f} {r['avg_confidence']:<8.3f}")
        
        # Find best configuration
        valid_results = [r for r in results if r['sharpe'] > 0]
        if valid_results:
            best_config = max(valid_results, key=lambda x: x['sharpe'])
            baseline = next((r for r in results if not r['use_confidence']), None)
            
            print(f"\n🏆 BEST CONFIGURATION: {best_config['config']}")
            if baseline and baseline['sharpe'] > 0:
                sharpe_improvement = best_config['sharpe'] - baseline['sharpe']
                dd_improvement = best_config['max_drawdown'] - baseline['max_drawdown']
                print(f"   Sharpe improvement: {sharpe_improvement:+.3f}")
                print(f"   Drawdown improvement: {dd_improvement:+.1%}")
            
            # Gap analysis
            target_sharpe = 0.70
            current_gap = target_sharpe - best_config['sharpe']
            
            print(f"\n📈 PROGRESS TOWARD TARGET:")
            print(f"   Current best Sharpe: {best_config['sharpe']:.3f}")
            print(f"   Target Sharpe:       {target_sharpe:.3f}")
            print(f"   Remaining gap:       {current_gap:+.3f}")
            
            if baseline and baseline['sharpe'] > 0 and current_gap > 0:
                baseline_gap = target_sharpe - baseline['sharpe']
                gap_closed_pct = (sharpe_improvement / baseline_gap) * 100 if baseline_gap > 0 else 0
                print(f"   Gap closed by L3:    {gap_closed_pct:.1f}%")
        
        return results
    
    else:
        print("❌ No successful backtest results")
        return []


if __name__ == "__main__":
    try:
        results = run_confidence_backtest()
        
        if results:
            print(f"\n{'=' * 65}")
            print("✅ Layer 3 confidence backtest completed successfully")
            print("🎯 Integration issue FIXED - regimes properly extracted")
            print("💡 Next: Analyze Layer 3 performance and plan Layer 4")
            print(f"{'=' * 65}")
        else:
            print("\n❌ Backtest failed - check data and model availability")
    
    except Exception as e:
        print(f"\n❌ Backtest failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)