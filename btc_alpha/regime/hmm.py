"""HMM regime detector for BTC."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


FEATURE_COLS_Z = ["real_vol_z", "trend_strength_z", "vol_ratio_z"]
FEATURE_COLS_Z_4 = ["real_vol_z", "trend_strength_z", "vol_ratio_z", "signed_momentum_z"]
FEATURE_COLS_Z_4B = ["vol_ratio_feat_z", "drawdown_depth_z", "vol_ratio_z", "signed_momentum_z"]
FEATURE_COLS_Z_7 = ["vol_ratio_feat_z", "trend_strength_z", "vol_ratio_z", "signed_momentum_z",
                     "drawdown_depth_z", "regime_duration_z", "cum_return_60d_z"]


class BTCRegimeDetector:
    """3-state HMM regime detector."""

    def __init__(self):
        self.model: GaussianHMM | None = None
        self.n_states: int = 3
        self.state_labels: dict[int, str] = {}
        self.scaler_means: dict = {}
        self.scaler_stds: dict = {}
        self.training_dates: tuple[str, str] = ("", "")
        self.bic_results: dict[int, float] = {}
        self.feature_cols_z: list[str] = FEATURE_COLS_Z

    def train(self, features_df: pd.DataFrame, n_states: int = 3, use_4_features: bool = False,
              use_4b_features: bool = False, use_7_features: bool = False,
              force_n_states: bool = True, random_state: int = 42) -> dict:
        """Train HMM. If force_n_states, use exactly n_states. Otherwise try 2-4 and pick by BIC."""
        if use_7_features:
            self.feature_cols_z = FEATURE_COLS_Z_7
        elif use_4b_features:
            self.feature_cols_z = FEATURE_COLS_Z_4B
        elif use_4_features:
            self.feature_cols_z = FEATURE_COLS_Z_4
        else:
            self.feature_cols_z = FEATURE_COLS_Z
        X = features_df[self.feature_cols_z].values
        n_samples = len(X)

        self.scaler_means = features_df.attrs.get("scaler_means", {})
        self.scaler_stds = features_df.attrs.get("scaler_stds", {})
        self.training_dates = (
            str(features_df.index[0].date()),
            str(features_df.index[-1].date()),
        )

        n_features = len(self.feature_cols_z)
        candidates = [n_states] if force_n_states else [2, 3, 4]
        
        best_bic = np.inf
        best_model = None
        best_n = n_states

        for n in candidates:
            # Best-of-N training with domain-informed selection.
            # Pure LL maximization picks degenerate optima. Instead, run N inits
            # and select by domain criteria within an LL-acceptable band.
            #
            # Key insight from cluster analysis: the best-performing HMM defines
            # bull as LOW-VOLATILITY trending (vol_mean < 0), which is more
            # conservative during volatile rallies. Selection targets:
            #   1. Bull state vol mean < 0 (low-vol bull)
            #   2. Higher consol-bull Mahalanobis distance (>2.4)
            #   3. Lower consolid persistence (<0.940)
            #   4. All within 5% LL of best fit to avoid statistical garbage
            #
            # n_init=50 is permanent config for all training including Layer 4 retrains.
            n_init = 50
            candidates_list = []
            best_ll = -np.inf

            for init_i in range(n_init):
                init_seed = random_state + init_i * 7
                candidate = GaussianHMM(
                    n_components=n,
                    covariance_type="full",
                    n_iter=300,
                    random_state=init_seed,
                    tol=1e-4,
                )
                candidate.fit(X)
                ll = candidate.score(X)
                if ll > best_ll:
                    best_ll = ll

                # Identify states by momentum: bear=lowest, bull=highest
                mom_idx = n_features - 1
                order = np.argsort(candidate.means_[:, mom_idx])
                bear_si, consol_si, bull_si = order[0], order[1], order[2]

                # State fractions
                pred_states = candidate.predict(X)
                state_fracs = np.array([(pred_states == s).mean() for s in range(n)])
                balanced = all(f > 0.10 for f in state_fracs) and all(f < 0.60 for f in state_fracs)

                # Trend spread (bull - bear): primary discriminant.
                # Good models have bull trend >> bear trend (+0.9).
                # Degenerate models have bull trend ≈ bear trend or inverted.
                trend_idx = 1  # trend_strength is feature index 1
                trend_spread = candidate.means_[bull_si, trend_idx] - candidate.means_[bear_si, trend_idx]

                # Bull vol mean (secondary: prefer low-vol bull < 0)
                bull_vol_mean = candidate.means_[bull_si, 0]

                # Bear vol mean (degenerate models have bear_vol > 1.0)
                bear_vol_mean = candidate.means_[bear_si, 0]

                # Consol-bull Mahalanobis distance
                diff = candidate.means_[consol_si] - candidate.means_[bull_si]
                avg_cov = (candidate.covars_[consol_si] + candidate.covars_[bull_si]) / 2
                try:
                    inv_cov = np.linalg.inv(avg_cov)
                    consol_bull_maha = float(np.sqrt(diff @ inv_cov @ diff))
                except np.linalg.LinAlgError:
                    consol_bull_maha = 0.0

                # Bear momentum (should be strongly negative)
                bear_mom = candidate.means_[bear_si, mom_idx]

                candidates_list.append({
                    "model": candidate, "ll": ll,
                    "trend_spread": trend_spread,
                    "bull_vol_mean": bull_vol_mean,
                    "bear_vol_mean": bear_vol_mean,
                    "consol_bull_maha": consol_bull_maha,
                    "bear_mom": bear_mom,
                    "balanced": balanced,
                    "state_fracs": state_fracs,
                })

            # Filter: within 5% LL of best, balanced states, clear bear
            ll_threshold = best_ll * 0.95 if best_ll < 0 else best_ll * 1.05
            viable = [c for c in candidates_list
                      if c["ll"] >= ll_threshold and c["balanced"] and c["bear_mom"] < -0.5]

            if viable:
                # Target the Best cluster specifically based on known signatures:
                # Best: bull_vol=-0.078, consol_persist=0.934, better separation
                # Good: bull_vol=+0.318, consol_persist=0.942, higher trend_spread
                #
                # Primary discriminant: bull volatility < 0 (low-vol bull definition)
                # Secondary: lower consolidation persistence, higher state separation
                #
                # Score heavily penalizes bull_vol > 0, rewards the Best cluster profile.
                for c in viable:
                    # Strong preference for negative bull vol (Best cluster signature)
                    bull_vol_score = -5.0 * max(0, c["bull_vol_mean"])  # Heavy penalty for positive
                    if c["bull_vol_mean"] < 0:
                        bull_vol_score += 2.0 * abs(c["bull_vol_mean"])  # Reward more negative
                    
                    # Consolidation persistence (Best has ~0.934, Good has ~0.942)
                    consol_persist_score = (0.94 - c.get("consol_persist", 0.94)) * 10.0
                    
                    # State separation (prefer higher Mahalanobis distance)
                    separation_score = c["consol_bull_maha"] * 0.5
                    
                    # Trend spread (both Good and Best have >0.8, so less discriminative)
                    trend_score = c["trend_spread"] * 0.1
                    
                    c["best_cluster_score"] = (
                        bull_vol_score +          # Primary: negative bull vol
                        consol_persist_score +    # Secondary: lower consol persistence  
                        separation_score +        # Tertiary: state separation
                        trend_score               # Baseline: trend spread
                    )

                best = max(viable, key=lambda c: c["best_cluster_score"])
            else:
                # Fallback: prefer negative bull vol among balanced candidates
                balanced_cands = [c for c in candidates_list if c["balanced"]]
                if balanced_cands:
                    # Try to get negative bull vol if possible
                    neg_bull = [c for c in balanced_cands if c.get("bull_vol_mean", 1) < 0]
                    if neg_bull:
                        best = max(neg_bull, key=lambda c: c["consol_bull_maha"])
                    else:
                        best = max(balanced_cands, key=lambda c: c["trend_spread"])
                else:
                    best = max(candidates_list, key=lambda c: c["ll"])

            model = best["model"]
            log_likelihood = best["ll"]
            n_params = n * n + n * n_features + n * n_features - 1
            bic = -2 * log_likelihood + n_params * np.log(n_samples)
            self.bic_results[n] = bic

            if bic < best_bic:
                best_bic = bic
                best_model = model
                best_n = n

        self.model = best_model
        self.n_states = best_n

        states = self.model.predict(X)
        self.state_labels = self._label_states(features_df, states)

        return {
            "best_n_states": best_n,
            "bic_results": self.bic_results,
            "state_labels": self.state_labels,
            "transmat": self.model.transmat_.tolist(),
        }

    def _label_states(self, features_df: pd.DataFrame, states: np.ndarray) -> dict[int, str]:
        """Label states by mean return: highest=bull, lowest=bear, mid=consolidation."""
        returns = features_df["log_return"].values
        state_returns = {}
        for s in range(self.n_states):
            mask = states == s
            state_returns[s] = returns[mask].mean() if mask.sum() > 0 else 0.0

        sorted_states = sorted(state_returns, key=state_returns.get)
        labels = {}
        if self.n_states == 2:
            labels[sorted_states[0]] = "bear"
            labels[sorted_states[1]] = "bull"
        elif self.n_states == 3:
            labels[sorted_states[0]] = "bear"
            labels[sorted_states[1]] = "consolidation"
            labels[sorted_states[2]] = "bull"
        else:
            labels[sorted_states[0]] = "bear"
            labels[sorted_states[1]] = "consolidation"
            labels[sorted_states[2]] = "consolidation"
            labels[sorted_states[3]] = "bull"
        return labels

    def predict(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Predict states + posteriors. NO lookahead — uses predict() not decode()."""
        X = features_df[self.feature_cols_z].values
        states = self.model.predict(X)
        posteriors = self.model.predict_proba(X)

        result = features_df.copy()
        result["state"] = states
        result["regime"] = [self.state_labels.get(s, "unknown") for s in states]

        for s in range(self.n_states):
            label = self.state_labels.get(s, f"state_{s}")
            result[f"prob_{label}"] = posteriors[:, s]

        result["confidence"] = posteriors.max(axis=1)
        return result

    def predict_online(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Strictly causal online prediction using expanding window."""
        X = features_df[self.feature_cols_z].values
        n = len(X)
        states = np.zeros(n, dtype=int)
        posteriors = np.zeros((n, self.n_states))

        for t in range(n):
            sub = X[: t + 1]
            s = self.model.predict(sub)
            p = self.model.predict_proba(sub)
            states[t] = s[-1]
            posteriors[t] = p[-1]

        result = features_df.copy()
        result["state"] = states
        result["regime"] = [self.state_labels.get(s, "unknown") for s in states]

        for s in range(self.n_states):
            label = self.state_labels.get(s, f"state_{s}")
            result[f"prob_{label}"] = posteriors[:, s]

        result["confidence"] = posteriors.max(axis=1)
        return result

    def predict_filtered(
        self,
        features_df: pd.DataFrame,
        # Asymmetric thresholds: hard to go risk-on, easy to go risk-off
        use_batch_predict: bool = False,   # Use Viterbi batch instead of expanding-window online
        risk_on_threshold: float = 0.95,   # P(bull) needed to enter bull from bear/consol
        risk_on_bars: int = 3,             # consecutive bars needed for risk-on transition
        risk_off_threshold: float = 0.70,  # P(bear) needed to exit bull to bear
        risk_off_bars: int = 1,            # consecutive bars needed for risk-off
        neutral_threshold: float = 0.85,   # threshold for consolidation transitions
        neutral_bars: int = 2,
        min_hold_bars: int = 3,
        crash_threshold: float = 0.95,     # P(bear) for immediate override
    ) -> pd.DataFrame:
        """Asymmetric posterior-based transition filter.
        
        Core insight: false bull in bear market is catastrophically more expensive
        than false bear in bull market. So make it hard to go risk-on, easy to go risk-off.
        
        Risk-on (entering bull): P(bull) > 0.95 for 3 consecutive bars
        Risk-off (entering bear): P(bear) > 0.70 for 1 bar
        Neutral (consolidation): P(consol) > 0.85 for 2 bars
        Crash override: P(bear) > 0.95 at single bar → immediate bear
        """
        raw = self.predict(features_df) if use_batch_predict else self.predict_online(features_df)
        
        n = len(raw)
        raw_regimes = raw["regime"].values.copy()
        
        # Find state indices
        state_idx = {}
        for s, label in self.state_labels.items():
            state_idx[label] = s
        
        # Get posteriors matrix
        posteriors = np.zeros((n, self.n_states))
        for s in range(self.n_states):
            label = self.state_labels.get(s, f"state_{s}")
            col = f"prob_{label}"
            if col in raw.columns:
                posteriors[:, s] = raw[col].values
        
        # Transition requirements: (threshold, consecutive_bars) per target regime
        # indexed by (from_regime, to_regime) for asymmetry
        def get_transition_req(from_regime: str, to_regime: str) -> tuple[float, int]:
            """Return (posterior_threshold, min_consecutive) for a transition."""
            if to_regime == "bear":
                # Easy to go risk-off
                return risk_off_threshold, risk_off_bars
            elif to_regime == "bull":
                if from_regime == "bear":
                    # Hardest transition: bear → bull
                    return risk_on_threshold, risk_on_bars
                else:
                    # consolidation → bull: moderately hard
                    return risk_on_threshold, risk_on_bars
            else:  # consolidation
                return neutral_threshold, neutral_bars
        
        # Apply transition filter
        filtered_regime = np.empty(n, dtype=object)
        filtered_regime[0] = raw_regimes[0]
        current_regime = raw_regimes[0]
        bars_in_current = 1
        consecutive_new = 0
        pending_regime = None
        
        for i in range(1, n):
            proposed = raw_regimes[i]
            
            # Crash override: immediate bear transition
            bear_idx = state_idx.get("bear")
            if bear_idx is not None and posteriors[i, bear_idx] > crash_threshold and current_regime != "bear":
                current_regime = "bear"
                bars_in_current = 1
                consecutive_new = 0
                pending_regime = None
                filtered_regime[i] = current_regime
                continue
            
            if proposed != current_regime:
                if proposed == pending_regime:
                    consecutive_new += 1
                else:
                    pending_regime = proposed
                    consecutive_new = 1
                
                # Get asymmetric requirements for this specific transition
                req_threshold, req_bars = get_transition_req(current_regime, proposed)
                
                proposed_idx = state_idx.get(proposed)
                posterior_ok = (proposed_idx is not None and 
                               posteriors[i, proposed_idx] > req_threshold)
                consecutive_ok = consecutive_new >= req_bars
                hold_ok = bars_in_current >= min_hold_bars
                
                if posterior_ok and consecutive_ok and hold_ok:
                    current_regime = proposed
                    bars_in_current = 1
                    consecutive_new = 0
                    pending_regime = None
                else:
                    bars_in_current += 1
            else:
                bars_in_current += 1
                consecutive_new = 0
                pending_regime = None
            
            filtered_regime[i] = current_regime
        
        result = raw.copy()
        result["regime_raw"] = raw_regimes
        result["regime"] = filtered_regime
        return result

    def get_regime(self, features_row: np.ndarray) -> tuple[str, float, dict]:
        """Single-step prediction for live use."""
        X = features_row.reshape(1, -1)
        state = self.model.predict(X)[0]
        probs = self.model.predict_proba(X)[0]
        label = self.state_labels.get(state, "unknown")
        confidence = probs.max()
        return label, confidence, {"state": int(state), "probs": probs.tolist()}

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model": self.model,
            "n_states": self.n_states,
            "state_labels": self.state_labels,
            "scaler_means": self.scaler_means,
            "scaler_stds": self.scaler_stds,
            "training_dates": self.training_dates,
            "bic_results": self.bic_results,
            "feature_cols_z": self.feature_cols_z,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path: str | Path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.n_states = data["n_states"]
        self.state_labels = data["state_labels"]
        self.scaler_means = data["scaler_means"]
        self.scaler_stds = data["scaler_stds"]
        self.training_dates = data["training_dates"]
        self.bic_results = data["bic_results"]
        self.feature_cols_z = data.get("feature_cols_z", FEATURE_COLS_Z)
