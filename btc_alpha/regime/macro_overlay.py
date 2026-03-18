"""
Layer 2: Macro Structural Overlay

Computes a daily macro regime score from:
  1. Funding rate (8h, from Gate.io/OKX) — crowd positioning signal
  2. BTC-SPX correlation (30d rolling) — risk-asset coupling
  3. DXY trend (20d ROC via UUP ETF) — dollar strength

Each signal produces a score. Weighted composite maps to a leverage ceiling:
  Favorable (score > +0.3): ceiling = 1.5x
  Neutral (-0.1 to +0.3): ceiling = 1.0x
  Unfavorable (score < -0.1): ceiling = 0.5x

Asymmetric transitions: drop ceiling immediately, raise with 3-day confirmation.

Per spec §4: operates daily, constrains Layer 1 HMM's maximum leverage.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class MacroConfig:
    """Weights and thresholds for macro overlay scoring."""
    # Signal weights (must sum to 1.0 across active signals)
    w_funding: float = 0.50       # Funding rate — strongest near-term signal
    w_correlation: float = 0.45   # BTC-SPX correlation
    w_dxy: float = 0.05           # Dollar strength (weak, conditional)

    # Funding rate thresholds
    funding_z_positive_extreme: float = 1.5   # Crowded longs → unfavorable
    funding_z_negative: float = -0.5          # Shorts paying

    # Correlation thresholds
    corr_low: float = 0.2    # Idiosyncratic BTC → favorable
    corr_high: float = 0.5   # Risk-asset coupling → unfavorable

    # DXY thresholds (20d ROC)
    dxy_weak: float = -0.01   # Weakening dollar → favorable
    dxy_strong: float = 0.01  # Strengthening dollar → unfavorable

    # Composite thresholds → leverage ceiling/floor
    favorable_threshold: float = 0.1
    unfavorable_threshold: float = -0.1

    # Bidirectional leverage mapping
    # Ceiling: max leverage HMM can use
    # Floor: min leverage for non-bear regimes (raises consolidation during favorable)
    favorable_ceiling: float = 1.5
    favorable_floor: float = 0.75   # Consolidation raised from 0.5x to 0.75x
    neutral_ceiling: float = 1.0
    neutral_floor: float = 0.0      # No floor change during neutral
    unfavorable_ceiling: float = 0.5
    unfavorable_floor: float = 0.0   # No floor during unfavorable

    # Transition asymmetry
    raise_confirmation_days: int = 3  # Days to confirm before raising ceiling/floor


class MacroOverlay:
    """Daily macro structural overlay that produces a leverage ceiling."""

    def __init__(self, config: MacroConfig | None = None):
        self.config = config or MacroConfig()

    def compute_signals(
        self,
        btc_daily: pd.DataFrame,
        funding_rates: pd.DataFrame,
        spy_daily: pd.DataFrame,
        uup_daily: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        Compute daily macro signals and composite score.

        Parameters
        ----------
        btc_daily : DataFrame with 'close' column, daily frequency, tz-naive index
        funding_rates : DataFrame with 'funding_rate' column, 8h frequency
        spy_daily : DataFrame with 'close' column, daily frequency
        uup_daily : DataFrame with 'close' column (DXY proxy), optional

        Returns DataFrame with daily macro signals and leverage ceiling.
        """
        cfg = self.config

        # Ensure all indices are tz-naive for alignment
        btc_daily = btc_daily.copy()
        btc_daily.index = pd.to_datetime(btc_daily.index).tz_localize(None)
        spy_daily = spy_daily.copy()
        spy_daily.index = pd.to_datetime(spy_daily.index).tz_localize(None)

        # Build daily index from BTC data
        btc_close = btc_daily["close"].resample("1D").last().dropna()
        spy_close = spy_daily["close"].resample("1D").last().dropna()

        # Align to common dates
        common_idx = btc_close.index.intersection(spy_close.index)
        result = pd.DataFrame(index=btc_close.index)

        # ── Signal 1: Funding Rate ──────────────────────────────────────

        # Resample 8h funding to daily average
        fr = funding_rates.copy()
        fr.index = pd.to_datetime(fr.index).tz_localize(None)
        daily_funding = fr["funding_rate"].resample("1D").mean().dropna()

        # 7-day average funding rate
        result["funding_7d_avg"] = daily_funding.rolling(7).mean()

        # Z-score: (7d avg - 90d mean) / 90d std
        funding_90d_mean = daily_funding.rolling(90).mean()
        funding_90d_std = daily_funding.rolling(90).std()
        result["funding_zscore"] = (
            (result["funding_7d_avg"] - funding_90d_mean) /
            (funding_90d_std + 1e-10)
        )

        # Score funding
        def score_funding(z):
            if pd.isna(z):
                return 0.0
            if z > cfg.funding_z_positive_extreme:
                return -1.0   # Crowded longs → unfavorable
            elif z < cfg.funding_z_negative:
                return 0.5    # Shorts paying → mildly favorable (contrarian)
            else:
                return 0.0    # Neutral
        result["funding_score"] = result["funding_zscore"].apply(score_funding)

        # ── Signal 2: BTC-SPX Correlation ───────────────────────────────

        btc_ret = btc_close.pct_change()
        spy_ret = spy_close.pct_change()
        # Align returns
        aligned = pd.DataFrame({"btc": btc_ret, "spy": spy_ret}).dropna()
        corr_30d = aligned["btc"].rolling(30).corr(aligned["spy"])
        result["btc_spy_corr"] = corr_30d

        # Score correlation
        def score_correlation(c):
            if pd.isna(c):
                return 0.0
            if c < cfg.corr_low:
                return 1.0    # Idiosyncratic → favorable
            elif c > cfg.corr_high:
                return -1.0   # Risk coupling → unfavorable
            else:
                return 0.0
        result["correlation_score"] = result["btc_spy_corr"].apply(score_correlation)

        # ── Signal 3: DXY Trend (via UUP) ──────────────────────────────

        if uup_daily is not None and len(uup_daily) > 0:
            uup = uup_daily.copy()
            uup.index = pd.to_datetime(uup.index).tz_localize(None)
            uup_close = uup["close"].resample("1D").last().dropna()
            dxy_roc_20d = uup_close.pct_change(20)
            result["dxy_roc_20d"] = dxy_roc_20d

            # BTC 30-day return for conditional DXY scoring
            btc_ret_30d = btc_close.pct_change(30)
            result["btc_ret_30d"] = btc_ret_30d

            # Conditional DXY scoring:
            # DXY rising + BTC rising = risk-on everything rally → neutral (not bearish)
            # DXY rising + BTC falling = flight to safety → unfavorable
            # DXY falling = favorable regardless
            def score_dxy_conditional(row):
                roc = row.get("dxy_roc_20d")
                btc_r = row.get("btc_ret_30d")
                if pd.isna(roc):
                    return 0.0
                if roc < cfg.dxy_weak:
                    return 1.0    # Weakening dollar → favorable
                elif roc > cfg.dxy_strong:
                    # Conditional: only unfavorable if BTC is also declining
                    if not pd.isna(btc_r) and btc_r > 0:
                        return 0.0    # Rising dollar + rising BTC = neutral
                    return -1.0       # Rising dollar + falling BTC = unfavorable
                else:
                    return 0.0

            result["dxy_score"] = result[["dxy_roc_20d", "btc_ret_30d"]].apply(
                score_dxy_conditional, axis=1
            )
        else:
            result["dxy_roc_20d"] = np.nan
            result["dxy_score"] = 0.0

        # ── Composite Score ─────────────────────────────────────────────

        result["composite_score"] = (
            cfg.w_funding * result["funding_score"] +
            cfg.w_correlation * result["correlation_score"] +
            cfg.w_dxy * result["dxy_score"]
        )

        # ── Leverage Ceiling ────────────────────────────────────────────

        def raw_ceiling(score):
            if pd.isna(score):
                return cfg.neutral_ceiling
            if score > cfg.favorable_threshold:
                return cfg.favorable_ceiling
            elif score < cfg.unfavorable_threshold:
                return cfg.unfavorable_ceiling
            else:
                return cfg.neutral_ceiling

        def raw_floor(score):
            if pd.isna(score):
                return cfg.neutral_floor
            if score > cfg.favorable_threshold:
                return cfg.favorable_floor
            elif score < cfg.unfavorable_threshold:
                return cfg.unfavorable_floor
            else:
                return cfg.neutral_floor

        result["raw_ceiling"] = result["composite_score"].apply(raw_ceiling)
        result["raw_floor"] = result["composite_score"].apply(raw_floor)

        # Asymmetric transition: immediate drops, 3-day confirm for raises
        result["leverage_ceiling"] = self._apply_asymmetric_transitions(
            result["raw_ceiling"], cfg.raise_confirmation_days
        )
        result["leverage_floor"] = self._apply_asymmetric_transitions(
            result["raw_floor"], cfg.raise_confirmation_days
        )

        # Macro regime label
        result["macro_regime"] = result["leverage_ceiling"].map(
            {cfg.favorable_ceiling: "favorable",
             cfg.neutral_ceiling: "neutral",
             cfg.unfavorable_ceiling: "unfavorable"}
        ).fillna("neutral")

        return result.dropna(subset=["composite_score"])

    @staticmethod
    def _apply_asymmetric_transitions(ceiling_series: pd.Series, confirm_days: int) -> pd.Series:
        """Drop ceiling immediately; raise only after confirm_days of sustained higher signal."""
        result = ceiling_series.copy()
        values = ceiling_series.values
        out = np.full_like(values, np.nan)
        out[0] = values[0]
        pending_raise = None
        pending_count = 0

        for i in range(1, len(values)):
            current = out[i - 1]
            signal = values[i]

            if pd.isna(signal):
                out[i] = current
                continue

            if signal < current:
                # Drop immediately
                out[i] = signal
                pending_raise = None
                pending_count = 0
            elif signal > current:
                # Raise requires confirmation
                if pending_raise == signal:
                    pending_count += 1
                else:
                    pending_raise = signal
                    pending_count = 1

                if pending_count >= confirm_days:
                    out[i] = signal
                    pending_raise = None
                    pending_count = 0
                else:
                    out[i] = current
            else:
                out[i] = current
                pending_raise = None
                pending_count = 0

        return pd.Series(out, index=ceiling_series.index, name="leverage_ceiling")

    def apply_to_predictions(
        self,
        pred: pd.DataFrame,
        macro_signals: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Apply macro leverage ceiling to HMM regime predictions.

        pred: DataFrame from HMM predict_filtered (4H bars)
        macro_signals: Daily DataFrame from compute_signals

        Returns pred with 'macro_ceiling' and 'effective_leverage' columns.
        """
        pred = pred.copy()

        # Map daily ceiling to 4H bars (forward-fill)
        daily_ceiling = macro_signals["leverage_ceiling"]
        pred["macro_ceiling"] = daily_ceiling.reindex(pred.index, method="ffill")
        pred["macro_ceiling"] = pred["macro_ceiling"].fillna(1.0)

        # Effective leverage = min(HMM leverage, macro ceiling)
        pred["effective_leverage"] = pred["leverage"].clip(upper=pred["macro_ceiling"])

        # Also carry through the macro regime label
        macro_regime = macro_signals["macro_regime"]
        pred["macro_regime"] = macro_regime.reindex(pred.index, method="ffill").fillna("neutral")

        return pred
