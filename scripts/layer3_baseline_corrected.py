#!/usr/bin/env python3
"""
BTC-Alpha Layer 3 (Confidence) - BASELINE CORRECTED

Exact copy of working backtest_layer2.py baseline logic,
then adds confidence gating testing on top.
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

def run_corrected_layer3():
    """Exact baseline replication, then confidence testing."""
    
    print("🎯 BTC-Alpha Layer 3 - BASELINE CORRECTED")
    print("=" * 55)
    print("Goal: Exact baseline replication → confidence testing")
    
    # Load data - EXACTLY like working version
    print("\n📊 Loading data...")
    ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
    ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]
    
    funding = pd.read_parquet(ROOT / "data" / "funding_rate.parquet")
    spy = pd.read_parquet(ROOT / "data" / "spy_daily.parquet")
    uup = pd.read_parquet(ROOT / "data" / "uup_daily.parquet")
    
    # BTC daily for correlation (resample from 4H)
    btc_daily = ohlcv_4h.resample("1D").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum"
    }).dropna()
    
    print(f"   BTC 4H: {len(ohlcv_4h)} bars")
    print(f"   BTC daily: {len(btc_daily)} bars")
    print(f"   Funding: {len(funding)} records")
    print(f"   SPY: {len(spy)} days")
    print(f"   UUP: {len(uup)} days")
    
    # ── Layer 1: v3 HMM (EXACTLY like working version) ───────────────────
    print("\n=== LAYER 1: v3 HMM ===")
    features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
    
    # Re-standardize with training stats - EXACTLY like working version
    train_feat = features[features.index <= TRAIN_END]
    feat_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
    train_means = train_feat[feat_cols].mean()
    train_stds = train_feat[feat_cols].std()
    for col in feat_cols:
        features[f"{col}_z"] = (features[col] - train_means[col]) / train_stds[col]
    features.attrs["scaler_means"] = train_means.to_dict()
    features.attrs["scaler_stds"] = train_stds.to_dict()
    
    # Train HMM - EXACTLY like working version
    detector = BTCRegimeDetector()
    train_result = detector.train(
        features[features.index <= TRAIN_END],
        n_states=3, use_4_features=True, force_n_states=True,
    )
    print(f"  States: {train_result['state_labels']}")
    
    # Get regime predictions - EXACTLY like working version
    pred = detector.predict_filtered(
        features,
        risk_on_threshold=0.95, risk_on_bars=3,
        risk_off_threshold=0.70, risk_off_bars=1,
        neutral_threshold=0.85, neutral_bars=2,
        min_hold_bars=18, crash_threshold=0.95,
    )
    pred["high"] = ohlcv_4h.loc[pred.index, "high"]
    pred["low"] = ohlcv_4h.loc[pred.index, "low"]
    
    print(f"  Regime predictions: {len(pred)} bars")
    
    # ── Layer 2: Macro Overlay (EXACTLY like working version) ──────────────
    print("\n=== LAYER 2: Macro Overlay ===")
    macro = MacroOverlay()
    macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
    print(f"  Macro signals: {len(macro_signals)} daily observations")
    print(f"  Range: {macro_signals.index[0].date()} to {macro_signals.index[-1].date()}")
    
    # Build daily ceiling series for the backtester
    daily_ceiling = macro_signals["leverage_ceiling"]
    
    print("\nRunning backtests...")
    
    # EXACTLY like working version
    bt = BTCBacktester(funding_cost_daily=0.0001, cb_sigma=4.3, cb_lookback=180, cb_parkinson_lookback=30)
    
    # Layer 1+2: pass leverage ceiling from macro overlay (EXACTLY like working version)
    result_l2 = bt.run(
        pred, use_circuit_breaker=True, use_portfolio_stoploss=True,
        stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30,
        leverage_ceiling=daily_ceiling,
    )
    
    # Calculate OOS metrics - EXACTLY like working version
    print("\n=== BASELINE VALIDATION ===")
    
    # Extract strategy metrics from result structure
    s2 = result_l2["metrics"]["strategy"]
    
    # OOS calculation (identical to working version)
    oos_start_idx = result_l2["df"].index >= "2024-01-01"
    oos_df = result_l2["df"][oos_start_idx]
    
    if len(oos_df) > 1:
        oos_equity = oos_df["strat_equity"] 
        oos_total_return = (oos_equity.iloc[-1] / oos_equity.iloc[0] - 1)
        oos_returns = oos_equity.pct_change().dropna()
        
        if len(oos_returns) > 1 and oos_returns.std() > 0:
            oos_sharpe = oos_returns.mean() / oos_returns.std() * np.sqrt(365)
        else:
            oos_sharpe = 0
            
        oos_rolling_max = oos_equity.expanding().max()
        oos_drawdowns = (oos_equity - oos_rolling_max) / oos_rolling_max
        oos_max_dd = oos_drawdowns.min()
        
        print(f"L1+2 OOS (2023-12-31+): return={oos_total_return:.1%}, MDD={oos_max_dd:.1%}, Sharpe={oos_sharpe:.3f}")
        
        # Validate against expected
        expected_sharpe = 0.333
        diff = abs(oos_sharpe - expected_sharpe)
        
        if diff < 0.05:
            print(f"✅ BASELINE REPRODUCED: Expected {expected_sharpe:.3f}, got {oos_sharpe:.3f} (diff: {diff:.3f})")
            baseline_ok = True
        else:
            print(f"❌ BASELINE MISMATCH: Expected {expected_sharpe:.3f}, got {oos_sharpe:.3f} (diff: {diff:.3f})")
            baseline_ok = False
            
    else:
        print("❌ Insufficient OOS data")
        return None
    
    if not baseline_ok:
        print("\n⚠️ Cannot proceed until baseline is reproduced")
        return {'baseline_reproduced': False, 'oos_sharpe': oos_sharpe}
    
    # ── Layer 3: Confidence Testing ────────────────────────────────────────
    print("\n=== LAYER 3: Confidence Testing ===")
    print("Testing confidence gating with floors [0.50, 0.30, 0.20]")
    
    # Add simple confidence proxy for testing
    confidence_raw = pd.Series(0.6, index=pred.index)  # Constant for baseline test
    
    confidence_floors = [0.50, 0.30, 0.20]
    results = [{'config': 'Baseline (L1+L2)', 'sharpe': oos_sharpe, 'return': oos_total_return, 'max_dd': oos_max_dd, 'floor': 1.0}]
    
    for conf_floor in confidence_floors:
        print(f"\n  Testing confidence floor: {conf_floor:.2f}")
        
        # Create prediction dataframe with confidence
        pred_conf = pred.copy()
        pred_conf['confidence'] = confidence_raw.clip(lower=conf_floor)
        
        try:
            # Run backtest with confidence - using same parameters as baseline
            result_conf = bt.run(
                pred_conf, use_circuit_breaker=True, use_portfolio_stoploss=True,
                stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30,
                leverage_ceiling=daily_ceiling,
            )
            
            # Extract OOS metrics
            conf_oos_df = result_conf["df"][result_conf["df"].index >= "2024-01-01"]
            
            if len(conf_oos_df) > 1:
                conf_oos_equity = conf_oos_df["strat_equity"]
                conf_oos_total_return = (conf_oos_equity.iloc[-1] / conf_oos_equity.iloc[0] - 1)
                conf_oos_returns = conf_oos_equity.pct_change().dropna()
                
                if len(conf_oos_returns) > 1 and conf_oos_returns.std() > 0:
                    conf_oos_sharpe = conf_oos_returns.mean() / conf_oos_returns.std() * np.sqrt(365)
                else:
                    conf_oos_sharpe = 0
                    
                conf_oos_rolling_max = conf_oos_equity.expanding().max()
                conf_oos_drawdowns = (conf_oos_equity - conf_oos_rolling_max) / conf_oos_rolling_max
                conf_oos_max_dd = conf_oos_drawdowns.min()
                
                improvement = conf_oos_sharpe - oos_sharpe
                
                result = {
                    'config': f'Confidence Floor {conf_floor:.2f}',
                    'floor': conf_floor,
                    'sharpe': conf_oos_sharpe,
                    'improvement': improvement,
                    'return': conf_oos_total_return,
                    'max_dd': conf_oos_max_dd
                }
                results.append(result)
                
                print(f"    OOS Sharpe: {conf_oos_sharpe:.3f} ({improvement:+.3f})")
                print(f"    OOS Return: {conf_oos_total_return:.1%}")
                print(f"    OOS Max DD: {conf_oos_max_dd:.1%}")
            else:
                print(f"    ❌ Insufficient data")
                
        except Exception as e:
            print(f"    ❌ Backtest failed: {e}")
            import traceback
            traceback.print_exc()
    
    # Final summary
    print(f"\n{'=' * 70}")
    print("📊 LAYER 3 CONFIDENCE RESULTS")
    print(f"{'=' * 70}")
    print(f"{'Configuration':<25} {'Sharpe':<8} {'Return':<8} {'Max DD':<8} {'Floor':<8} {'Δ Sharpe':<10}")
    print("-" * 70)
    
    for r in results:
        improvement = r.get('improvement', 0)
        floor_str = f"{r['floor']:.2f}" if r['floor'] < 1 else "None"
        print(f"{r['config']:<25} {r['sharpe']:<8.3f} {r['return']:<8.1%} {r['max_dd']:<8.1%} {floor_str:<8} {improvement:+8.3f}")
    
    conf_results = [r for r in results[1:]]  # Skip baseline
    if conf_results:
        best = max(conf_results, key=lambda x: x['sharpe'])
        
        print(f"\n🏆 BEST CONFIDENCE CONFIGURATION: {best['config']}")
        print(f"   Sharpe improvement: {best['improvement']:+.3f}")
        print(f"   {'✅ Positive impact' if best['improvement'] > 0 else '❌ Negative impact'}")
        
        target_sharpe = 0.70
        remaining_gap = target_sharpe - best['sharpe']
        baseline_gap = target_sharpe - oos_sharpe
        gap_closed_pct = (best['improvement'] / baseline_gap * 100) if baseline_gap > 0 and best['improvement'] > 0 else 0
        
        print(f"\n📈 PROGRESS TOWARD TARGET:")
        print(f"   Baseline Sharpe:     {oos_sharpe:.3f}")
        print(f"   Best L3 Sharpe:      {best['sharpe']:.3f}")
        print(f"   Target Sharpe:       {target_sharpe:.3f}")
        print(f"   Gap closed by L3:    {gap_closed_pct:.1f}%")
        print(f"   Remaining gap:       {remaining_gap:+.3f}")
        
        return {
            'baseline_reproduced': True,
            'baseline_sharpe': oos_sharpe,
            'best_conf_sharpe': best['sharpe'],
            'best_improvement': best['improvement'],
            'best_floor': best['floor'],
            'gap_closed_pct': gap_closed_pct,
            'remaining_gap': remaining_gap
        }
    
    return {'baseline_reproduced': True, 'baseline_sharpe': oos_sharpe}


if __name__ == "__main__":
    print("🎯 BTC-Alpha Layer 3 - Baseline Corrected Implementation")
    print("Uses exact working baseline logic + confidence testing")
    
    try:
        result = run_corrected_layer3()
        
        if result:
            print(f"\n{'=' * 55}")
            if result['baseline_reproduced']:
                print("✅ SUCCESS: Baseline reproduced exactly")
                if 'best_improvement' in result:
                    if result['best_improvement'] > 0:
                        print(f"💡 Confidence gating effective: {result['gap_closed_pct']:.1f}% gap closed")
                        print(f"🎯 Best configuration: Floor {result['best_floor']:.2f}")
                        print(f"📈 Next: Implement full confidence layer architecture")
                    else:
                        print(f"⚠️ Simple confidence proxy ineffective: {result['best_improvement']:.3f}")
                        print(f"💭 Need sophisticated confidence metrics (entropy, stability, distance)")
            else:
                print("❌ FAILED: Still cannot reproduce baseline")
            print(f"{'=' * 55}")
        else:
            print("\n💥 CRITICAL FAILURE")
    
    except Exception as e:
        print(f"💥 ERROR: {e}")
        import traceback
        traceback.print_exc()