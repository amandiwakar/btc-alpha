"""
BTC-Alpha Production Configuration — LOCKED
============================================
Approved: 2026-03-12
Status: Paper trading

This is the single source of truth for the production system.
Do NOT modify without explicit approval from Aman.
"""

# ── Layer 1: HMM ────────────────────────────────────────────────────────

LAYER1 = {
    "version": "v3",
    "n_states": 3,
    "features": ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"],
    "training_window": ("2021-01-01", "2023-12-31"),
    "n_init": 50,
    "selection": "domain_informed",  # targets Best cluster (bull_vol < 0)
    "interval": "4h",
    "window_preset": "v3",
    "include_asymmetry": True,
    "force_n_states": True,

    # Asymmetric transition filters
    "risk_on_threshold": 0.95,
    "risk_on_bars": 3,
    "risk_off_threshold": 0.70,
    "risk_off_bars": 1,
    "neutral_threshold": 0.85,
    "neutral_bars": 2,
    "min_hold_bars": 18,
    "crash_threshold": 0.95,
}

# ── Layer 2: Macro Overlay ──────────────────────────────────────────────

LAYER2 = {
    "mode": "ceiling_only",  # bidirectional floor not activated (insufficient signals)
    "weights": {
        "funding_rate": 0.50,
        "btc_spy_correlation": 0.45,
        "dxy": 0.05,  # conditional on BTC 30d return
    },
    # MacroOverlay uses default config from MacroConfig dataclass
}

# ── Layer 3: Confidence Gate ────────────────────────────────────────────

LAYER3 = {
    "confidence_floor": 0.50,  # clip HMM posterior max to minimum 0.50
    # Effect: worst-case leverage is 50% of regime-implied level
    # Mean OOS confidence ~0.97, so most bars unaffected
    # Primary benefit: smooths low-confidence transitions
}

# ── Risk Controls ───────────────────────────────────────────────────────

RISK = {
    "max_leverage": 1.5,
    "circuit_breaker": {
        "sigma": 4.3,
        "lookback": 180,
        "parkinson_lookback": 30,
    },
    "portfolio_stoploss": {
        "dd_threshold": -0.30,
        "cooldown_days": 30,
    },
    "funding_cost_daily": 0.0001,
}

# ── Performance (as of 2026-03-12) ──────────────────────────────────────

BENCHMARKS = {
    "oos_period": "2024-01-01 to 2026-03-12",
    "system_sharpe": 0.604,
    "system_mdd": -0.306,
    "system_avg_leverage": 0.42,
    "buyhold_sharpe": 0.464,
    "buyhold_mdd": -0.500,
    "verdict": "Sharpe +0.14 over buy-hold, MDD 19.4pp less drawdown",
}

# ── Rebalance ───────────────────────────────────────────────────────────

REBALANCE = {
    "frequency": "4h",  # every bar (continuous, not discrete rebalance)
    "execution": "alpaca_paper",  # paper trading phase
    "live_execution": "coinbase_advanced",  # future live trading
}
