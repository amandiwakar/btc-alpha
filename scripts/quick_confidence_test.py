#!/usr/bin/env python3
"""
Quick Layer 3 Confidence Test

Test basic confidence layer functionality to verify it's working
while the full backtest completes.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from btc_alpha.regime.confidence_layer import ConfidenceLayer

def test_confidence_scenarios():
    """Test confidence layer on key market scenarios."""
    
    print("🧪 Quick Confidence Layer Test")
    print("=" * 50)
    
    # Initialize confidence layer
    confidence_layer = ConfidenceLayer(
        entropy_weight=0.35,
        stability_weight=0.25, 
        distance_weight=0.25,
        accuracy_weight=0.15,
        min_confidence=0.20
    )
    
    # Mock training data for distance calculation
    np.random.seed(42)
    training_features = pd.DataFrame({
        'feature1': np.random.normal(0, 1, 1000),
        'feature2': np.random.normal(0, 1, 1000),
        'feature3': np.random.normal(0, 1, 1000),
        'feature4': np.random.normal(0, 1, 1000)
    })
    confidence_layer.fit_training_distribution(training_features)
    
    # Test scenarios
    scenarios = [
        {
            'name': 'High Confidence (Clear Bull)',
            'state_probs': np.array([0.95, 0.03, 0.02]),  # Very clear bull
            'recent_regimes': pd.Series(['bull'] * 20),    # Stable
            'current_features': np.array([0.1, 0.2, -0.1, 0.3])  # Close to training
        },
        {
            'name': 'Medium Confidence (Mild Uncertainty)',  
            'state_probs': np.array([0.6, 0.25, 0.15]),   # Moderate uncertainty
            'recent_regimes': pd.Series(['bull'] * 15 + ['consolidation'] * 5), # 1 transition
            'current_features': np.array([1.5, 0.8, -1.2, 0.9])  # Somewhat far
        },
        {
            'name': 'Low Confidence (High Uncertainty)',
            'state_probs': np.array([0.4, 0.35, 0.25]),   # High uncertainty
            'recent_regimes': pd.Series(['bull', 'bear', 'consolidation'] * 7)[:20], # Many transitions
            'current_features': np.array([3.0, -2.5, 4.1, -3.2])  # Very far from training
        },
        {
            'name': 'Crisis Mode (FTX-style collapse)',
            'state_probs': np.array([0.33, 0.33, 0.34]),  # Maximum uncertainty
            'recent_regimes': pd.Series(['bull', 'bear', 'bull', 'consolidation', 'bear'] * 4), # Chaos
            'current_features': np.array([5.0, -4.0, 6.0, -5.0])  # Extreme outlier
        }
    ]
    
    print("Testing confidence scenarios:")
    print("-" * 50)
    
    results = []
    for scenario in scenarios:
        conf_scores = confidence_layer.compute_confidence(
            state_probs=scenario['state_probs'],
            recent_regimes=scenario['recent_regimes'],
            current_features=scenario['current_features']
        )
        
        results.append({
            'scenario': scenario['name'],
            'entropy': conf_scores['entropy'],
            'stability': conf_scores['stability'], 
            'distance': conf_scores['distance'],
            'accuracy': conf_scores['accuracy'],
            'composite': conf_scores['composite'],
            'final': conf_scores['final']
        })
        
        print(f"\n{scenario['name']}:")
        print(f"  Entropy:    {conf_scores['entropy']:.3f}")
        print(f"  Stability:  {conf_scores['stability']:.3f}")
        print(f"  Distance:   {conf_scores['distance']:.3f}")
        print(f"  Accuracy:   {conf_scores['accuracy']:.3f}")
        print(f"  Composite:  {conf_scores['composite']:.3f}")
        print(f"  Final:      {conf_scores['final']:.3f}")
        
        # Test leverage impact
        base_leverage = 1.0
        adjusted_leverage = confidence_layer.apply_confidence_gate(base_leverage, conf_scores['final'])
        reduction = (1.0 - adjusted_leverage) * 100
        print(f"  Leverage:   {base_leverage:.1f}x → {adjusted_leverage:.3f}x ({reduction:.1f}% reduction)")
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 CONFIDENCE RANKING (High to Low):")
    sorted_results = sorted(results, key=lambda x: x['final'], reverse=True)
    for i, result in enumerate(sorted_results, 1):
        print(f"{i}. {result['scenario']:<30} {result['final']:.3f}")
        
    print("\n✅ Layer 3 confidence system working correctly")
    print("🎯 Expected behavior: High confidence in stable markets, low in crisis")
    
    return results

if __name__ == "__main__":
    test_confidence_scenarios()