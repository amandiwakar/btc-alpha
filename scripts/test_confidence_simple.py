#!/usr/bin/env python3
"""
Simple Confidence Layer Test

Basic test to verify confidence layer concept and integration.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from btc_alpha.regime.confidence_layer import ConfidenceLayer


def test_confidence_components():
    """Test individual confidence components."""
    
    print("🧪 Testing Confidence Layer Components")
    print("=" * 50)
    
    confidence_layer = ConfidenceLayer()
    
    # Test 1: Posterior Entropy
    print("\n1. Posterior Entropy Test:")
    high_confidence_probs = np.array([0.9, 0.05, 0.05])  # Very certain
    medium_confidence_probs = np.array([0.6, 0.3, 0.1])   # Somewhat certain
    low_confidence_probs = np.array([0.4, 0.3, 0.3])      # Uncertain
    
    high_entropy_conf = confidence_layer._compute_posterior_entropy(high_confidence_probs)
    med_entropy_conf = confidence_layer._compute_posterior_entropy(medium_confidence_probs)
    low_entropy_conf = confidence_layer._compute_posterior_entropy(low_confidence_probs)
    
    print(f"   High certainty [0.9, 0.05, 0.05]: {high_entropy_conf:.3f}")
    print(f"   Med certainty [0.6, 0.3, 0.1]:   {med_entropy_conf:.3f}")
    print(f"   Low certainty [0.4, 0.3, 0.3]:   {low_entropy_conf:.3f}")
    
    assert high_entropy_conf > med_entropy_conf > low_entropy_conf, "Entropy confidence order wrong"
    print("   ✅ Entropy test passed")
    
    # Test 2: Regime Stability
    print("\n2. Regime Stability Test:")
    stable_regimes = pd.Series(['bull'] * 15 + ['consolidation'] * 5)  # 1 transition
    unstable_regimes = pd.Series(['bull', 'bear', 'bull', 'consolidation'] * 5)  # Many transitions
    
    stable_conf = confidence_layer._compute_regime_stability(stable_regimes)
    unstable_conf = confidence_layer._compute_regime_stability(unstable_regimes)
    
    print(f"   Stable regimes (1 transition):   {stable_conf:.3f}")
    print(f"   Unstable regimes (19 transitions): {unstable_conf:.3f}")
    
    assert stable_conf > unstable_conf, "Stability confidence order wrong"
    print("   ✅ Stability test passed")
    
    # Test 3: Feature Distance (synthetic)
    print("\n3. Feature Distance Test:")
    
    # Create synthetic training data (4 features, normal distribution)
    np.random.seed(42)
    training_data = pd.DataFrame(np.random.normal(0, 1, (1000, 4)), 
                                columns=['feat1', 'feat2', 'feat3', 'feat4'])
    confidence_layer.fit_training_distribution(training_data)
    
    # Test points
    close_point = np.array([0.1, -0.2, 0.3, -0.1])  # Close to training mean
    far_point = np.array([3.0, 4.0, -3.5, 2.8])     # Far from training distribution
    
    close_conf = confidence_layer._compute_feature_distance(close_point)
    far_conf = confidence_layer._compute_feature_distance(far_point)
    
    print(f"   Close to training data:  {close_conf:.3f}")
    print(f"   Far from training data:  {far_conf:.3f}")
    
    assert close_conf > far_conf, "Distance confidence order wrong"
    print("   ✅ Distance test passed")
    
    # Test 4: Rolling Accuracy
    print("\n4. Rolling Accuracy Test:")
    
    # Synthetic predictions and returns
    perfect_predictions = pd.Series(['bull'] * 10 + ['bear'] * 10 + ['consolidation'] * 10)
    perfect_returns = pd.Series([0.05] * 10 + [-0.05] * 10 + [0.01] * 10)  # Matches predictions
    
    poor_predictions = pd.Series(['bull'] * 10 + ['bear'] * 10 + ['consolidation'] * 10)
    poor_returns = pd.Series([-0.05] * 10 + [0.05] * 10 + [0.08] * 10)     # Opposite of predictions
    
    perfect_acc = confidence_layer._compute_rolling_accuracy(perfect_predictions, perfect_returns)
    poor_acc = confidence_layer._compute_rolling_accuracy(poor_predictions, poor_returns)
    
    print(f"   Perfect predictions: {perfect_acc:.3f}")
    print(f"   Poor predictions:    {poor_acc:.3f}")
    
    assert perfect_acc > poor_acc, "Accuracy confidence order wrong"
    print("   ✅ Accuracy test passed")
    
    return True


def test_composite_confidence():
    """Test composite confidence scoring."""
    
    print("\n" + "=" * 50)
    print("🎯 Testing Composite Confidence Scoring")
    print("=" * 50)
    
    confidence_layer = ConfidenceLayer(
        entropy_weight=0.30,
        stability_weight=0.25,
        distance_weight=0.25,
        accuracy_weight=0.20,
        min_confidence=0.20
    )
    
    # Setup synthetic training distribution
    np.random.seed(42)
    training_data = pd.DataFrame(np.random.normal(0, 1, (1000, 4)), 
                                columns=['feat1', 'feat2', 'feat3', 'feat4'])
    confidence_layer.fit_training_distribution(training_data)
    
    # Test scenarios
    scenarios = [
        {
            "name": "High Confidence",
            "state_probs": np.array([0.95, 0.03, 0.02]),
            "regimes": pd.Series(['bull'] * 20),
            "features": np.array([0.1, -0.1, 0.2, 0.0]),
            "predictions": pd.Series(['bull'] * 15),
            "returns": pd.Series([0.05] * 15)
        },
        {
            "name": "Medium Confidence", 
            "state_probs": np.array([0.6, 0.3, 0.1]),
            "regimes": pd.Series(['bull'] * 10 + ['consolidation'] * 10),
            "features": np.array([0.5, -0.8, 1.2, 0.3]),
            "predictions": pd.Series(['bull'] * 8 + ['consolidation'] * 7),
            "returns": pd.Series([0.03] * 8 + [0.01] * 7)
        },
        {
            "name": "Low Confidence",
            "state_probs": np.array([0.4, 0.35, 0.25]),
            "regimes": pd.Series(['bull', 'bear', 'bull', 'consolidation'] * 5),
            "features": np.array([2.5, 3.0, -2.8, 2.2]),
            "predictions": pd.Series(['bull'] * 8 + ['bear'] * 7),
            "returns": pd.Series([-0.02] * 8 + [0.04] * 7)  # Wrong predictions
        }
    ]
    
    print(f"{'Scenario':<20} {'Entropy':<8} {'Stability':<8} {'Distance':<8} {'Accuracy':<8} {'Composite':<10} {'Final':<8}")
    print("-" * 80)
    
    results = []
    for scenario in scenarios:
        confidence_scores = confidence_layer.compute_confidence(
            state_probs=scenario["state_probs"],
            recent_regimes=scenario["regimes"],
            current_features=scenario["features"],
            predictions=scenario["predictions"],
            actual_returns=scenario["returns"]
        )
        
        print(f"{scenario['name']:<20} {confidence_scores['entropy']:<8.3f} "
              f"{confidence_scores['stability']:<8.3f} {confidence_scores['distance']:<8.3f} "
              f"{confidence_scores['accuracy']:<8.3f} {confidence_scores['composite']:<10.3f} "
              f"{confidence_scores['final']:<8.3f}")
        
        results.append({
            'name': scenario['name'],
            'final_confidence': confidence_scores['final']
        })
    
    # Verify ordering
    high_conf = results[0]['final_confidence']
    med_conf = results[1]['final_confidence'] 
    low_conf = results[2]['final_confidence']
    
    print(f"\n📊 Confidence Ordering:")
    print(f"   High: {high_conf:.3f}")
    print(f"   Med:  {med_conf:.3f}")
    print(f"   Low:  {low_conf:.3f}")
    
    assert high_conf > med_conf > low_conf, f"Confidence ordering failed: {high_conf} > {med_conf} > {low_conf}"
    print("   ✅ Confidence ordering correct")
    
    return results


def test_leverage_application():
    """Test confidence gating on leverage."""
    
    print("\n" + "=" * 50)  
    print("📈 Testing Confidence-Gated Leverage")
    print("=" * 50)
    
    confidence_layer = ConfidenceLayer()
    
    base_leverage = 1.0  # Full leverage from Layers 1+2
    
    test_cases = [
        {"confidence": 1.0, "expected_lev": 1.0, "desc": "Perfect confidence"},
        {"confidence": 0.8, "expected_lev": 0.8, "desc": "High confidence"},
        {"confidence": 0.5, "expected_lev": 0.5, "desc": "Medium confidence"},
        {"confidence": 0.3, "expected_lev": 0.3, "desc": "Low confidence"},
        {"confidence": 0.1, "expected_lev": 0.1, "desc": "Very low confidence"}
    ]
    
    print(f"{'Case':<25} {'Base Lev':<10} {'Confidence':<12} {'Final Lev':<10} {'Reduction':<10}")
    print("-" * 70)
    
    for case in test_cases:
        final_leverage = confidence_layer.apply_confidence_gate(
            base_leverage, case["confidence"]
        )
        reduction = (1 - final_leverage / base_leverage) * 100
        
        print(f"{case['desc']:<25} {base_leverage:<10.2f} {case['confidence']:<12.2f} "
              f"{final_leverage:<10.2f} {reduction:<10.1f}%")
        
        assert abs(final_leverage - case["expected_lev"]) < 1e-6, f"Leverage calculation wrong for {case['desc']}"
    
    print("   ✅ Leverage gating working correctly")
    
    return True


if __name__ == "__main__":
    print("🧪 BTC-Alpha Confidence Layer Component Tests")
    print("=" * 60)
    
    try:
        # Test individual components
        test_confidence_components()
        
        # Test composite scoring
        test_composite_confidence()
        
        # Test leverage application
        test_leverage_application()
        
        print("\n" + "=" * 60)
        print("✅ ALL TESTS PASSED")
        print("🚀 Confidence Layer ready for integration")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)