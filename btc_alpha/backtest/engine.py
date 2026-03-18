"""Vectorized backtest engine for regime-gated leveraged BTC strategy."""

import numpy as np
import pandas as pd

from btc_alpha.regime.position_sizer import PositionSizer
from btc_alpha.regime.circuit_breaker import VolCircuitBreaker


class BTCBacktester:
    """Single-asset leveraged backtest with regime gating and circuit breaker."""

    def __init__(self, funding_cost_daily: float = 0.0001,
                 cb_sigma: float = 3.0, cb_lookback: int = 72,
                 cb_parkinson_lookback: int = 20):
        self.funding_cost_daily = funding_cost_daily
        self.cb_sigma = cb_sigma
        self.cb_lookback = cb_lookback
        self.cb_parkinson_lookback = cb_parkinson_lookback
        self.sizer = PositionSizer()

    def run(
        self,
        df: pd.DataFrame,
        use_circuit_breaker: bool = True,
        use_portfolio_stoploss: bool = True,
        stoploss_dd_threshold: float = -0.30,
        stoploss_cooldown_days: int = 5,
        leverage_ceiling: pd.Series | None = None,
        leverage_floor: pd.Series | None = None,
    ) -> dict:
        """Run backtest.

        df must contain: close, log_return, regime, confidence
        Plus optionally high, low for Parkinson circuit breaker.
        leverage_ceiling: optional Series capping max leverage per bar.
        leverage_floor: optional Series setting min leverage per bar (only raises, never lowers bear=0).
        Returns dict with equity curves, metrics, etc.
        """
        df = df.copy()
        log_ret = df["log_return"].values
        # Convert log returns to arithmetic returns for correct leverage math
        arith_ret = np.exp(log_ret) - 1.0
        n = len(df)

        # Detect if daily data (for Parkinson CB)
        has_hl = "high" in df.columns and "low" in df.columns

        # Circuit breaker
        cb = VolCircuitBreaker(
            vol_threshold_sigma=self.cb_sigma,
            lookback_periods=self.cb_lookback,
            parkinson_lookback=self.cb_parkinson_lookback,
            cooldown_hours=24,
            half_lev_hours=24,
        )

        scalars = np.zeros(n)
        leverages = np.zeros(n)
        cb_triggers = np.zeros(n, dtype=bool)
        stoploss_triggers = np.zeros(n, dtype=bool)

        # Portfolio stop-loss state
        peak_equity = 1.0
        stoploss_flat_until = -1  # index until which we stay flat

        for i in range(n):
            regime = df["regime"].iloc[i]
            confidence = df["confidence"].iloc[i]

            # Check circuit breaker
            cb_cooldown = False
            cb_phase = "clear"
            if use_circuit_breaker and i >= 72:
                if has_hl:
                    # Parkinson mode for daily data
                    result = cb.check(
                        pd.Series(log_ret[max(0, i - 72): i + 1],
                                  index=df.index[max(0, i - 72): i + 1]),
                        high=df["high"].iloc[max(0, i - 72): i + 1],
                        low=df["low"].iloc[max(0, i - 72): i + 1],
                    )
                else:
                    recent = pd.Series(
                        log_ret[max(0, i - 72): i + 1],
                        index=df.index[max(0, i - 72): i + 1],
                    )
                    result = cb.check(recent)
                if result["triggered"]:
                    cb_triggers[i] = True
                now = df.index[i]
                if isinstance(now, pd.Timestamp):
                    now = now.to_pydatetime()
                cb_cooldown, cb_phase = cb.is_in_cooldown(now)

            scalar = self.sizer.get_scalar(regime, confidence, cb_cooldown, cb_phase)

            # Portfolio stop-loss override
            if use_portfolio_stoploss and i > 0:
                # Compute current equity from already-calculated returns
                # We need to track equity incrementally
                pass  # handled below after computing return

            # Check if we're in stoploss cooldown
            if use_portfolio_stoploss and i <= stoploss_flat_until:
                scalar = 0.0

            scalars[i] = scalar
            leverages[i] = self.sizer.get_leverage(scalar)

        # Apply leverage floor (bidirectional macro — raises consolidation during favorable)
        # Floor only applies to non-bear bars (bear=0x is sacred)
        if leverage_floor is not None:
            floor_vals = leverage_floor.reindex(df.index, method="ffill").fillna(0.0).values
            regimes = df["regime"].values
            for i in range(len(leverages)):
                if regimes[i] != "bear" and leverages[i] > 0:
                    leverages[i] = max(leverages[i], floor_vals[i])

        # Apply leverage ceiling (Layer 2 macro overlay)
        if leverage_ceiling is not None:
            ceil_vals = leverage_ceiling.reindex(df.index, method="ffill").fillna(1.5).values
            leverages = np.minimum(leverages, ceil_vals)

        # Strategy returns with arithmetic returns and leverage
        strat_ret = np.zeros(n)
        strat_equity = np.ones(n)

        # We need a second pass for portfolio stoploss since it depends on equity
        if use_portfolio_stoploss:
            peak_equity = 1.0
            stoploss_flat_until = -1
            stoploss_active = False  # True while in a drawdown episode

            for i in range(1, n):
                lev = leverages[i - 1]

                # Check stoploss override
                if i <= stoploss_flat_until:
                    # Hard lockout period — completely flat
                    lev = 0.0
                elif stoploss_active:
                    # After lockout: only re-enter on confirmed bull regime
                    # This leverages the asymmetric transition filter — bull entry
                    # requires P(bull) > 0.95 for 3 consecutive bars
                    regime_i = df["regime"].iloc[i - 1] if "regime" in df.columns else "bear"
                    if regime_i == "bull":
                        lev = min(lev, 0.75)  # cautious re-entry
                    else:
                        lev = 0.0

                # Funding cost only applies to borrowed portion (leverage > 1.0)
                funding = max(lev - 1.0, 0.0) * self.funding_cost_daily
                strat_ret[i] = lev * arith_ret[i] - funding
                strat_equity[i] = strat_equity[i - 1] * (1 + strat_ret[i])

                # Update peak and check drawdown
                if strat_equity[i] > peak_equity:
                    peak_equity = strat_equity[i]
                    stoploss_active = False  # recovered, reset episode
                dd = (strat_equity[i] - peak_equity) / peak_equity
                if dd < stoploss_dd_threshold and not stoploss_active:
                    # First trigger of this drawdown episode
                    stoploss_flat_until = i + stoploss_cooldown_days
                    stoploss_triggers[i] = True
                    stoploss_active = True
        else:
            for i in range(1, n):
                lev = leverages[i - 1]
                funding = max(lev - 1.0, 0.0) * self.funding_cost_daily
                strat_ret[i] = lev * arith_ret[i] - funding
                strat_equity[i] = strat_equity[i - 1] * (1 + strat_ret[i])

        # Buy-and-hold equity (arithmetic returns, 1x)
        bh_equity = np.cumprod(1 + arith_ret)

        # Drawdowns
        strat_peak = np.maximum.accumulate(strat_equity)
        strat_dd = (strat_equity - strat_peak) / strat_peak
        bh_peak = np.maximum.accumulate(bh_equity)
        bh_dd = (bh_equity - bh_peak) / bh_peak

        # Metrics
        years = n / 365.0
        metrics = {
            "strategy": self._calc_metrics(strat_ret, strat_equity, strat_dd, years),
            "buy_hold": self._calc_metrics(arith_ret, bh_equity, bh_dd, years),
        }

        # Regime stats
        regimes = df["regime"].values
        for r in ["bull", "consolidation", "bear"]:
            metrics[f"time_in_{r}"] = (regimes == r).sum() / n
        metrics["regime_transitions"] = (regimes[1:] != regimes[:-1]).sum()
        metrics["cb_triggers"] = int(cb_triggers.sum())
        metrics["stoploss_triggers"] = int(stoploss_triggers.sum())

        result_df = pd.DataFrame(
            {
                "close": df["close"].values,
                "log_return": log_ret,
                "arith_return": arith_ret,
                "regime": regimes,
                "confidence": df["confidence"].values,
                "scalar": scalars,
                "leverage": leverages,
                "strat_return": strat_ret,
                "strat_equity": strat_equity,
                "strat_drawdown": strat_dd,
                "bh_equity": bh_equity,
                "bh_drawdown": bh_dd,
                "cb_trigger": cb_triggers,
                "stoploss_trigger": stoploss_triggers,
            },
            index=df.index,
        )

        return {"df": result_df, "metrics": metrics}

    @staticmethod
    def _calc_metrics(returns, equity, drawdown, years):
        total_ret = equity[-1] / equity[0] - 1
        cagr = (1 + total_ret) ** (1 / max(years, 0.01)) - 1
        vol = np.std(returns) * np.sqrt(365)
        sharpe = (np.mean(returns) * 365) / (vol + 1e-10)
        downside = np.std(returns[returns < 0]) * np.sqrt(365)
        sortino = (np.mean(returns) * 365) / (downside + 1e-10)
        max_dd = drawdown.min()
        return {
            "total_return": total_ret,
            "cagr": cagr,
            "max_drawdown": max_dd,
            "sharpe": sharpe,
            "sortino": sortino,
            "annual_vol": vol,
        }
