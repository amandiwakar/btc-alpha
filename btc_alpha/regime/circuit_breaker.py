"""Vol-spike circuit breaker for emergency deleveraging."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd


class VolCircuitBreaker:
    """Monitors realized vol for extreme spikes and triggers emergency flat.
    
    Supports two modes:
    - Intraday: 5-bar rolling realized vol of returns
    - Daily: Parkinson volatility from high/low prices
    """

    def __init__(
        self,
        vol_threshold_sigma: float = 3.0,
        lookback_periods: int = 72,
        cooldown_hours: int = 24,
        half_lev_hours: int = 24,
        parkinson_lookback: int = 20,
    ):
        self.vol_threshold_sigma = vol_threshold_sigma
        self.lookback_periods = lookback_periods
        self.cooldown_hours = cooldown_hours
        self.half_lev_hours = half_lev_hours
        self.parkinson_lookback = parkinson_lookback
        self.last_trigger_time: datetime | None = None

    def _parkinson_vol(self, high: pd.Series, low: pd.Series) -> pd.Series:
        """Compute per-bar Parkinson volatility from high/low."""
        return np.sqrt(1.0 / (4.0 * np.log(2)) * (np.log(high / low)) ** 2)

    def check(
        self,
        recent_returns: pd.Series,
        high: pd.Series | None = None,
        low: pd.Series | None = None,
    ) -> dict:
        """Check if circuit breaker should fire.
        
        If high/low provided, uses Parkinson vol (daily mode).
        Otherwise uses rolling realized vol of returns (intraday mode).
        """
        use_parkinson = high is not None and low is not None

        if use_parkinson:
            if len(high) < self.parkinson_lookback + 5:
                return {"triggered": False, "vol": 0.0, "threshold": 0.0, "cooldown_until": None}
            
            pvol = self._parkinson_vol(high, low)
            vol_mean = pvol.rolling(self.parkinson_lookback).mean()
            vol_std = pvol.rolling(self.parkinson_lookback).std()
            
            current_vol = pvol.iloc[-1]
            threshold = vol_mean.iloc[-1] + self.vol_threshold_sigma * vol_std.iloc[-1]
        else:
            if len(recent_returns) < max(self.lookback_periods, 10):
                return {"triggered": False, "vol": 0.0, "threshold": 0.0, "cooldown_until": None}

            rolling_vol = recent_returns.rolling(5).std()
            vol_mean = rolling_vol.rolling(self.lookback_periods).mean()
            vol_std = rolling_vol.rolling(self.lookback_periods).std()

            current_vol = rolling_vol.iloc[-1]
            threshold = vol_mean.iloc[-1] + self.vol_threshold_sigma * vol_std.iloc[-1]

        if np.isnan(current_vol) or np.isnan(threshold):
            return {"triggered": False, "vol": 0.0, "threshold": 0.0, "cooldown_until": None}

        triggered = current_vol > threshold

        if triggered:
            now = recent_returns.index[-1] if hasattr(recent_returns.index[-1], 'hour') else datetime.now()
            if isinstance(now, pd.Timestamp):
                now = now.to_pydatetime()
            self.last_trigger_time = now
            cooldown_until = now + timedelta(hours=self.cooldown_hours + self.half_lev_hours)
        else:
            cooldown_until = None

        return {
            "triggered": triggered,
            "vol": float(current_vol),
            "threshold": float(threshold),
            "cooldown_until": cooldown_until,
        }

    def is_in_cooldown(self, now: datetime) -> tuple[bool, str]:
        if self.last_trigger_time is None:
            return False, "clear"

        elapsed = (now - self.last_trigger_time).total_seconds() / 3600.0

        if elapsed < self.cooldown_hours:
            return True, "flat"
        elif elapsed < self.cooldown_hours + self.half_lev_hours:
            return True, "half"
        else:
            return False, "clear"

    def reset(self):
        self.last_trigger_time = None
