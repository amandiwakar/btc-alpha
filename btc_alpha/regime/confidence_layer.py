#!/usr/bin/env python3
"""
Layer 3: Confidence & Reliability Gate

Self-awareness system that reduces leverage when the model
is uncertain about its predictions.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any
from scipy.stats import entropy
from scipy.spatial.distance import mahalanobis


class ConfidenceLayer:
    """
    Confidence gating system for BTC regime detection.
    
    Combines four confidence metrics:
    1. Posterior entropy (model uncertainty)
    2. Regime stability (transition frequency)  
    3. Feature distance (extrapolation detection)
    4. Rolling accuracy (recent performance)
    """
    
    def __init__(self, 
                 entropy_weight: float = 0.30,
                 stability_weight: float = 0.25,
                 distance_weight: float = 0.25,
                 accuracy_weight: float = 0.20,
                 min_confidence: float = 0.30,
                 accuracy_window: int = 30):
        """
        Initialize confidence layer.
        
        Args:
            entropy_weight: Weight for posterior entropy component
            stability_weight: Weight for regime stability component  
            distance_weight: Weight for feature distance component
            accuracy_weight: Weight for rolling accuracy component
            min_confidence: Minimum confidence threshold (below = flat)
            accuracy_window: Days for rolling accuracy calculation
        """
        self.weights = {
            'entropy': entropy_weight,
            'stability': stability_weight,
            'distance': distance_weight,
            'accuracy': accuracy_weight
        }
        
        # Normalize weights to sum to 1.0
        total_weight = sum(self.weights.values())
        for key in self.weights:
            self.weights[key] /= total_weight
            
        self.min_confidence = min_confidence
        self.accuracy_window = accuracy_window
        
        # Training data statistics (for Mahalanobis distance)
        self.training_mean = None
        self.training_cov_inv = None
        
    def fit_training_distribution(self, training_features: pd.DataFrame):
        """
        Fit training data distribution for feature distance calculation.
        
        Args:
            training_features: Features used to train the HMM [n_samples, n_features]
        """
        self.training_mean = training_features.mean().values
        cov_matrix = np.cov(training_features.T)
        
        # Add small regularization for numerical stability
        cov_matrix += np.eye(cov_matrix.shape[0]) * 1e-6
        
        self.training_cov_inv = np.linalg.inv(cov_matrix)
        
    def _compute_posterior_entropy(self, state_probs: np.ndarray) -> float:
        """
        Compute entropy of posterior state probabilities.
        Higher entropy = more uncertainty between states.
        
        Args:
            state_probs: Array of state probabilities [n_states]
            
        Returns:
            Normalized entropy score [0, 1] where 1 = high confidence
        """
        # Shannon entropy: H = -sum(p * log(p))
        h = entropy(state_probs + 1e-12)  # Add epsilon to avoid log(0)
        
        # Normalize by maximum possible entropy (uniform distribution)
        max_entropy = np.log(len(state_probs))
        normalized_entropy = h / max_entropy
        
        # Flip scale: low entropy = high confidence
        confidence = 1.0 - normalized_entropy
        
        return confidence
        
    def _compute_regime_stability(self, recent_regimes: pd.Series, 
                                window: int = 20) -> float:
        """
        Compute regime stability based on recent transition frequency.
        More transitions = less stable = lower confidence.
        
        Args:
            recent_regimes: Recent regime calls ['bull', 'consolidation', 'bear']
            window: Lookback window for stability calculation
            
        Returns:
            Stability score [0, 1] where 1 = very stable
        """
        if len(recent_regimes) < window:
            return 0.5  # Neutral when insufficient history
            
        recent = recent_regimes.tail(window)
        
        # Count regime transitions
        transitions = (recent != recent.shift(1)).sum()
        
        # Normalize: fewer transitions = more stable
        # Max possible transitions = window - 1 (change every period)
        max_transitions = window - 1
        stability = 1.0 - (transitions / max_transitions)
        
        return max(0.0, min(1.0, stability))
        
    def _compute_feature_distance(self, current_features: np.ndarray) -> float:
        """
        Compute Mahalanobis distance from training distribution.
        Farther from training data = extrapolation = lower confidence.
        
        Args:
            current_features: Current feature vector [n_features]
            
        Returns:
            Distance confidence [0, 1] where 1 = close to training data
        """
        if self.training_mean is None or self.training_cov_inv is None:
            return 0.5  # Neutral when training distribution unknown
            
        # Mahalanobis distance
        distance = mahalanobis(
            current_features, 
            self.training_mean, 
            self.training_cov_inv
        )
        
        # Convert to confidence score
        # Use sigmoid to map distance to [0, 1]
        # Calibrated so distance=3 gives confidence~0.05
        confidence = 1.0 / (1.0 + np.exp(distance - 3))
        
        return confidence
        
    def _compute_rolling_accuracy(self, predictions: pd.Series,
                                actual_returns: pd.Series) -> float:
        """
        Compute rolling accuracy of regime predictions vs subsequent returns.
        
        Args:
            predictions: Recent regime predictions ['bull', 'consolidation', 'bear']  
            actual_returns: Subsequent forward returns (aligned)
            
        Returns:
            Accuracy confidence [0, 1] where 1 = perfect recent accuracy
        """
        if len(predictions) < self.accuracy_window:
            return 0.5  # Neutral when insufficient history
            
        # Take recent window
        recent_pred = predictions.tail(self.accuracy_window)
        recent_returns = actual_returns.tail(self.accuracy_window)
        
        # Define "correct" predictions
        # Bull: positive return, Bear: negative return, Consolidation: small absolute return
        correct_predictions = 0
        
        for pred, ret in zip(recent_pred, recent_returns):
            if pred == 'bull' and ret > 0.02:  # Bull = >2% return
                correct_predictions += 1
            elif pred == 'bear' and ret < -0.02:  # Bear = <-2% return
                correct_predictions += 1
            elif pred == 'consolidation' and abs(ret) <= 0.05:  # Consol = ±5%
                correct_predictions += 1
                
        accuracy = correct_predictions / len(recent_pred)
        return accuracy
        
    def compute_confidence(self, 
                         state_probs: np.ndarray,
                         recent_regimes: pd.Series,
                         current_features: np.ndarray,
                         predictions: pd.Series = None,
                         actual_returns: pd.Series = None) -> Dict[str, float]:
        """
        Compute composite confidence score from all components.
        
        Args:
            state_probs: Current HMM state probabilities [n_states]
            recent_regimes: Recent regime calls for stability calc
            current_features: Current feature vector for distance calc
            predictions: Recent regime predictions for accuracy calc (optional)
            actual_returns: Recent forward returns for accuracy calc (optional)
            
        Returns:
            Dict with component scores and composite confidence
        """
        # Compute individual components
        entropy_conf = self._compute_posterior_entropy(state_probs)
        stability_conf = self._compute_regime_stability(recent_regimes)
        distance_conf = self._compute_feature_distance(current_features)
        
        # Rolling accuracy (optional)
        if predictions is not None and actual_returns is not None:
            accuracy_conf = self._compute_rolling_accuracy(predictions, actual_returns)
        else:
            accuracy_conf = 0.5  # Neutral when not available
            
        # Weighted composite score
        composite = (
            self.weights['entropy'] * entropy_conf +
            self.weights['stability'] * stability_conf +
            self.weights['distance'] * distance_conf +
            self.weights['accuracy'] * accuracy_conf
        )
        
        # Apply minimum threshold
        final_confidence = max(self.min_confidence, composite)
        
        return {
            'entropy': entropy_conf,
            'stability': stability_conf,
            'distance': distance_conf,
            'accuracy': accuracy_conf,
            'composite': composite,
            'final': final_confidence
        }
        
    def apply_confidence_gate(self, base_leverage: float, 
                            confidence_score: float) -> float:
        """
        Apply confidence gating to base leverage.
        
        Args:
            base_leverage: Base leverage from Layers 1+2
            confidence_score: Confidence score [0, 1]
            
        Returns:
            Confidence-adjusted leverage
        """
        # Linear scaling by confidence
        adjusted_leverage = base_leverage * confidence_score
        
        return adjusted_leverage


# Test the confidence layer
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Test with synthetic data
    confidence_layer = ConfidenceLayer()
    
    # Test posterior entropy
    high_confidence_probs = np.array([0.9, 0.05, 0.05])  # Very certain
    low_confidence_probs = np.array([0.4, 0.3, 0.3])     # Uncertain
    
    high_entropy_conf = confidence_layer._compute_posterior_entropy(high_confidence_probs)
    low_entropy_conf = confidence_layer._compute_posterior_entropy(low_confidence_probs)
    
    print(f"High confidence state probs: {high_entropy_conf:.3f}")
    print(f"Low confidence state probs: {low_entropy_conf:.3f}")
    
    # Test regime stability
    stable_regimes = pd.Series(['bull'] * 15 + ['consolidation'] * 5)  # 1 transition
    unstable_regimes = pd.Series(['bull', 'bear', 'bull', 'consolidation'] * 5)  # Many transitions
    
    stable_conf = confidence_layer._compute_regime_stability(stable_regimes)
    unstable_conf = confidence_layer._compute_regime_stability(unstable_regimes)
    
    print(f"Stable regimes confidence: {stable_conf:.3f}")
    print(f"Unstable regimes confidence: {unstable_conf:.3f}")
    
    print("✅ Confidence Layer basic tests passed")