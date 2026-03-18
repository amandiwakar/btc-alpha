"""Regime → leverage/scalar mapping with portfolio stop-loss."""


class PositionSizer:
    """Maps regime + confidence + circuit breaker status to position scalar."""

    MAX_LEVERAGE = 1.5

    REGIME_SCALARS = {
        "bull": {"high": 1.00, "low": 0.75},
        "consolidation": {"any": 0.25},
        "bear": {"any": 0.00},
    }

    def __init__(self, stoploss_dd_threshold: float = -0.30, stoploss_cooldown_days: int = 5):
        self.stoploss_dd_threshold = stoploss_dd_threshold
        self.stoploss_cooldown_days = stoploss_cooldown_days

    def get_scalar(
        self,
        regime: str,
        confidence: float,
        cb_in_cooldown: bool = False,
        cb_phase: str = "clear",
    ) -> float:
        if cb_phase == "flat":
            return 0.0

        mapping = self.REGIME_SCALARS.get(regime, {"any": 0.0})
        if "any" in mapping:
            scalar = mapping["any"]
        elif confidence > 0.8:
            scalar = mapping["high"]
        else:
            scalar = mapping["low"]

        if cb_phase == "half":
            scalar *= 0.5

        return scalar

    @classmethod
    def get_leverage(cls, scalar: float) -> float:
        """Scalar maps to leverage, capped at MAX_LEVERAGE."""
        return min(scalar * cls.MAX_LEVERAGE, cls.MAX_LEVERAGE)

    def check_portfolio_stoploss(
        self,
        current_equity: float,
        peak_equity: float,
    ) -> tuple[bool, str]:
        """Check if portfolio drawdown exceeds threshold.
        
        Returns (triggered, reason).
        """
        if peak_equity <= 0:
            return False, "clear"
        dd = (current_equity - peak_equity) / peak_equity
        if dd < self.stoploss_dd_threshold:
            return True, f"drawdown {dd:.1%} exceeds {self.stoploss_dd_threshold:.0%} threshold"
        return False, "clear"
