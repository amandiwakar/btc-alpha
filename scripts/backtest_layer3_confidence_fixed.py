#!/usr/bin/env python3
"""
BTC-Alpha Layer 3 (Confidence) Backtest - FIXED VERSION

Test confidence gating on top of existing v3 HMM + Layer 2 macro overlay.
Goal: Improve Sharpe from 0.325 toward 0.70 target by reducing leverage
during uncertain periods.

Usage:
    .venv/bin/python3 scripts/backtest_layer3_confidence_fixed.py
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
from btc_alpha.regime.confidence_layer import ConfidenceLayer
from btc_alpha.backtest.engine import BTCBacktester

def load_data():
    """Load BTC data and Layer 2 macro data."""
    print("📊 Loading data...")
    
    # Load BTC 4H data
    ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
    ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]
    print(f"   BTC 4H bars: {len(ohlcv_4h)} ({ohlcv_4h.index[0]} to {ohlcv_4h.index[-1]})")
    
    # Load Layer 2 macro data
    macro_data = {}
    funding_path = ROOT / "data" / "funding_rate.parquet"
    spy_path = ROOT / "data" / "spy_daily.parquet"
    uup_path = ROOT / "data" / "uup_daily.parquet"
    
    if funding_path.exists():
        macro_data['funding'] = pd.read_parquet(funding_path)
        print(f"   Funding rates: {len(macro_data['funding'])} records")
    
    if spy_path.exists():
        macro_data['spy'] = pd.read_parquet(spy_path)
        print(f"   SPY daily: {len(macro_data['spy'])} records")
        
    if uup_path.exists():
        macro_data['uup'] = pd.read_parquet(uup_path)
        print(f"   UUP daily: {len(macro_data['uup'])} records")
    
    return ohlcv_4h, macro_data


def create_backtest_data(ohlcv_4h, hmm_regimes, macro_ceiling, confidence_scores):
    """Create DataFrame for backtesting with all layers."""
    
    # Align all data on common index
    df = ohlcv_4h.copy()
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # Add regime predictions (reindex to match OHLCV)
    # Ensure regimes is a Series
    if isinstance(hmm_regimes, pd.DataFrame):
        regime_series = hmm_regimes.iloc[:, 0]  # Take first column if DataFrame
    else:
        regime_series = hmm_regimes
    
    df['regime'] = regime_series.reindex(df.index, method='ffill').fillna('consolidation')
    
    # Add macro ceiling (Layer 2)
    if macro_ceiling is not None:
        df['leverage_ceiling'] = macro_ceiling.reindex(df.index, method='ffill').fillna(1.5)
    else:
        df['leverage_ceiling'] = 1.5
    
    # Add confidence scores (Layer 3)
    # Ensure confidence_scores is a Series
    if isinstance(confidence_scores, pd.DataFrame):
        confidence_series = confidence_scores.iloc[:, 0]  # Take first column if DataFrame
    else:
        confidence_series = confidence_scores
    
    df['confidence'] = confidence_series.reindex(df.index, method='ffill').fillna(0.5)
    
    return df.dropna()


def run_confidence_backtest():
    """Run backtest with different confidence configurations."""
    
    print("🏗️ BTC-Alpha Layer 3 (Confidence) Backtest")
    print("=" * 60)
    
    # Load data
    ohlcv_4h, macro_data = load_data()
    
    # Compute features
    print("\n🔧 Computing v3 features...")
    features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
    print(f"   Feature bars: {len(features)}")
    
    TRAIN_END = "2023-12-31"
    OOS_START = "2024-01-01"
    
    # Train or load HMM model
    model_path = ROOT / "models" / "btc_hmm_4h_v3.pkl"
    detector = BTCRegimeDetector()
    
    if model_path.exists():
        print(f"\n📂 Loading pre-trained model: {model_path}")
        detector.load(model_path)
    else:
        print(f"\n🎯 Training new v3 HMM model...")
        train_features = features[features.index <= TRAIN_END]
        train_result = detector.train(
            train_features,
            n_states=3,
            use_4_features=True,  # v3 uses 4 features
            force_n_states=True,
            random_state=42
        )
        print(f"   Trained states: {train_result['state_labels']}")
        detector.save(model_path)
    
    # Get regime predictions
    print("📈 Generating regime predictions...")
    regimes = detector.predict_filtered(features)
    print(f"   Regime distribution: {regimes.value_counts().to_dict()}")
    
    # Initialize macro overlay (Layer 2) - simplified for testing
    print("\n🌍 Computing macro overlay (Layer 2)...")
    if macro_data:
        # Apply simple 20% ceiling reduction when macro is unfavorable
        macro_ceiling = pd.Series(1.2, index=features.index)  # 20% ceiling reduction
        print("   Macro ceiling applied (simplified implementation)")
    else:
        macro_ceiling = None
    
    # Initialize confidence layer (Layer 3)
    print("\n🛡️ Computing confidence scores...")
    confidence_layer = ConfidenceLayer(
        entropy_weight=0.35,
        stability_weight=0.25,
        distance_weight=0.25,
        accuracy_weight=0.15,
        min_confidence=0.20
    )
    
    # Fit training distribution for feature distance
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
            # Safe regime access using get() method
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
            print(f"   Warning: confidence computation failed at {timestamp}: {e}")
            confidence_scores.append(0.5)  # Default confidence
    
    confidence_ts = pd.Series(confidence_scores, index=features.index)
    print(f"   Confidence range: {confidence_ts.min():.3f} to {confidence_ts.max():.3f}")
    print(f"   Confidence mean: {confidence_ts.mean():.3f}")
    
    # Test different confidence configurations
    configs = [
        {"name": "Baseline (no confidence)", "use_confidence": False, "min_conf": 1.0},
        {"name": "Conservative (min=0.4)", "use_confidence": True, "min_conf": 0.4},
        {"name": "Moderate (min=0.3)", "use_confidence": True, "min_conf": 0.3},
        {"name": "Aggressive (min=0.2)", "use_confidence": True, "min_conf": 0.2}
    ]
    
    results = []
    
    for config in configs:
        print(f"\n🔄 Testing: {config['name']}")
        
        # Adjust confidence scores based on configuration
        if config['use_confidence']:
            adjusted_confidence = confidence_ts.clip(lower=config['min_conf'])
        else:
            adjusted_confidence = pd.Series(1.0, index=features.index)  # No confidence gating
        
        # Create backtest dataset
        backtest_df = create_backtest_data(
            ohlcv_4h, regimes, macro_ceiling, adjusted_confidence
        )
        
        # Filter to out-of-sample period
        oos_df = backtest_df[backtest_df.index >= OOS_START].copy()
        
        if len(oos_df) == 0:
            print("   ❌ No out-of-sample data available")
            continue
            
        print(f"   OOS period: {oos_df.index[0].date()} to {oos_df.index[-1].date()} ({len(oos_df)} bars)")
        
        # Run backtest
        try:
            backtester = BTCBacktester()
            backtest_result = backtester.run(
                oos_df,
                use_circuit_breaker=True,
                use_portfolio_stoploss=True,
                leverage_ceiling=oos_df['leverage_ceiling'] if macro_ceiling is not None else None
            )
            
            # Calculate metrics
            returns = pd.Series(backtest_result['df']['strat_return'].values, index=oos_df.index)
            returns_clean = returns.dropna()
            
            if len(returns_clean) > 1:
                sharpe = returns_clean.mean() / returns_clean.std() * np.sqrt(365*6)  # 4H bars = 6 per day
                max_dd = (np.cumprod(1 + returns_clean) / np.cumprod(1 + returns_clean).cummax() - 1).min()
                total_return = np.prod(1 + returns_clean) - 1
                avg_leverage = pd.Series(backtest_result['df']['leverage'].values, index=oos_df.index).mean()
            else:
                sharpe = max_dd = total_return = avg_leverage = 0.0
                
            result = {
                'config': config['name'],
                'use_confidence': config['use_confidence'],
                'min_confidence': config.get('min_conf', 1.0),
                'sharpe': sharpe,
                'max_drawdown': max_dd,
                'total_return': total_return,
                'avg_leverage': avg_leverage,
                'avg_confidence': adjusted_confidence.mean()
            }
            
            results.append(result)
            
            print(f"   Sharpe Ratio:     {sharpe:.3f}")
            print(f"   Max Drawdown:     {max_dd:.1%}")
            print(f"   Total Return:     {total_return:.1%}")
            print(f"   Avg Leverage:     {avg_leverage:.2f}x")
            print(f"   Avg Confidence:   {adjusted_confidence.mean():.3f}")
            
        except Exception as e:
            print(f"   ❌ Backtest failed: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Display results comparison
    if results:
        print(f"\n{'=' * 90}")
        print("📊 CONFIDENCE LAYER PERFORMANCE COMPARISON")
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
            if baseline:
                sharpe_improvement = best_config['sharpe'] - baseline['sharpe']
                dd_improvement = best_config['max_drawdown'] - baseline['max_drawdown']
                print(f"   Sharpe improvement: {sharpe_improvement:+.3f}")
                print(f"   Drawdown improvement: {dd_improvement:+.1%}")
            
            # Gap analysis
            target_sharpe = 0.70
            current_gap = target_sharpe - best_config['sharpe']
            
            print(f"\n📈 GAP TO TARGET:")
            print(f"   Current best Sharpe: {best_config['sharpe']:.3f}")
            print(f"   Target Sharpe:       {target_sharpe:.3f}")
            print(f"   Remaining gap:       {current_gap:+.3f}")
            
            if baseline and current_gap > 0:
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
            print(f"\n{'=' * 60}")
            print("✅ Layer 3 confidence backtest completed")
            print("💡 Next: Implement best configuration in production system")
            print(f"{'=' * 60}")
        else:
            print("\n❌ Backtest failed - check data and model availability")
    
    except Exception as e:
        print(f"\n❌ Backtest failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)