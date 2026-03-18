#!/usr/bin/env python3
"""
BTC-Alpha Paper Trading Runner

End-to-end pipeline: fetch latest 4H bars → compute features → HMM regime →
macro overlay → confidence gate → position sizing → execute via Alpaca.

Runs every 4 hours via cron. Single-asset leveraged BTC strategy.

Usage:
    python scripts/paper_trade.py                  # dry run (default)
    python scripts/paper_trade.py --execute         # submit orders to Alpaca paper
    python scripts/paper_trade.py --status          # show current position + regime
    python scripts/paper_trade.py --force           # skip freshness check

Environment:
    ALPACA_API_KEY, ALPACA_API_SECRET — paper trading credentials
    (or APCA_API_KEY_ID, APCA_API_SECRET_KEY)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ── Project setup ────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from btc_alpha.data.features import compute_features
from btc_alpha.regime.hmm import BTCRegimeDetector
from btc_alpha.regime.macro_overlay import MacroOverlay
from btc_alpha.regime.position_sizer import PositionSizer
from btc_alpha.regime.circuit_breaker import VolCircuitBreaker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("btc_paper_trade")

# ── Configuration (must match EXECUTION_SPEC_v1.0.md) ───────────────────

SYMBOL = "BTC/USD"
ALPACA_SYMBOL = "BTC/USD"

# Regime
TRAIN_START = "2021-01-01"
TRAIN_END = "2023-12-31"
N_STATES = 3
N_INIT = 50
FEATURES = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]

# Confidence gate (Layer 3)
CONFIDENCE_FLOOR = 0.50

# Circuit breaker
CB_SIGMA = 4.3
CB_LOOKBACK = 180
CB_PARKINSON_LOOKBACK = 30

# Risk
MAX_LEVERAGE = 1.5
FUNDING_COST_DAILY = 0.0001
STOPLOSS_DD_THRESHOLD = -0.30
STOPLOSS_COOLDOWN_DAYS = 30

# Execution
MIN_TRADE_SIZE_USD = 10.0  # Alpaca minimum for BTC
MIN_REBALANCE_HOURS = 3.5  # Don't run twice within 3.5h (safety margin for 4h cron)
BTC_ALPHA_ALLOCATION = 40_000.0  # Max capital allocated to BTC-Alpha (shared paper account)

# Paths
STATE_FILE = ROOT / "data" / "paper_trade_state.json"
SIM_STATE_FILE = ROOT / "data" / "sim_state.json"
TRADE_LOG = ROOT / "data" / "trade_log.jsonl"
REGIME_LOG = ROOT / "data" / "regime_log.jsonl"


# ── Helpers ──────────────────────────────────────────────────────────────

def load_state() -> dict:
    """Load paper trade state from disk."""
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return {
        "last_run": None,
        "last_regime": None,
        "last_leverage": None,
        "last_confidence": None,
        "peak_equity_usd": None,
        "stoploss_flat_until": None,
        "run_count": 0,
    }


def save_state(state: dict):
    """Persist state to disk."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def append_log(path: Path, entry: dict):
    """Append a JSON line to a log file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def load_alpaca_credentials() -> tuple[str, str]:
    """Load Alpaca API credentials."""
    key = os.environ.get("ALPACA_API_KEY") or os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("ALPACA_API_SECRET") or os.environ.get("APCA_API_SECRET_KEY")
    if not key or not secret:
        # Try local config.yaml, then alpha-engine's config
        import yaml
        for config_path in [ROOT / "config.yaml", ROOT.parent / "alpha-engine" / "config.yaml"]:
            if config_path.exists():
                try:
                    with open(config_path) as f:
                        config = yaml.safe_load(f)
                    key = key or config.get("alpaca", {}).get("api_key", "")
                    secret = secret or config.get("alpaca", {}).get("api_secret", "")
                    if key and secret:
                        break
                except Exception:
                    pass
    if not key or not secret:
        raise EnvironmentError("Set ALPACA_API_KEY/ALPACA_API_SECRET")
    return key, secret


# ── Step 1: Fetch latest 4H data ────────────────────────────────────────

def fetch_latest_4h_bars(lookback_days: int = 120) -> pd.DataFrame:
    """Fetch recent BTC 1H bars from Alpaca, resample to 4H.
    
    We need ~120 days of history for feature computation (60-bar windows on 4H).
    """
    from alpaca.data.historical import CryptoHistoricalDataClient
    from alpaca.data.requests import CryptoBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from datetime import timedelta

    logger.info(f"Fetching {lookback_days} days of 1H BTC bars from Alpaca...")
    client = CryptoHistoricalDataClient()

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=lookback_days)

    # Fetch in monthly chunks to avoid API limits
    all_bars = []
    current = start
    while current < end:
        chunk_end = min(current + timedelta(days=30), end)
        req = CryptoBarsRequest(
            symbol_or_symbols=[SYMBOL],
            timeframe=TimeFrame(1, TimeFrameUnit.Hour),
            start=current,
            end=chunk_end,
        )
        bars = client.get_crypto_bars(req)
        df = bars.df
        if not df.empty:
            if isinstance(df.index, pd.MultiIndex):
                df = df.droplevel("symbol")
            all_bars.append(df)
        current = chunk_end

    if not all_bars:
        raise RuntimeError("No BTC bars returned from Alpaca")

    df_1h = pd.concat(all_bars).sort_index()
    df_1h = df_1h[~df_1h.index.duplicated(keep="first")]

    # Resample 1H → 4H
    df_4h = df_1h.resample("4h").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna()

    logger.info(f"  Got {len(df_1h)} 1H bars → {len(df_4h)} 4H bars")
    return df_4h


# ── Frozen model path ────────────────────────────────────────────────────
# The validated model trained on 2021-01-01 to 2023-12-31 with domain-informed
# selection (Best cluster: bull_vol < 0). This model is FROZEN — it does not
# retrain every run. Retraining only happens on the 90-day Layer 4 schedule.
FROZEN_MODEL_PATH = ROOT / "models" / "btc_hmm_4h_2021_2023.pkl"
DIAGNOSTIC_LOG = ROOT / "data" / "diagnostic_log.jsonl"


# ── Step 2: Run regime pipeline ──────────────────────────────────────────

def run_regime_pipeline(ohlcv_4h: pd.DataFrame) -> dict:
    """Run full L1→L2→L3 pipeline on 4H data using FROZEN model parameters.
    
    CRITICAL: The HMM model is loaded from a saved pickle trained on 2021-2023.
    It is NOT retrained every run. The backtest that produced Sharpe 0.604 / MDD -30.6%
    used fixed model parameters. Retraining on 720 recent bars is a completely
    different (untested) system.
    
    Returns dict with current regime, leverage, confidence, and diagnostics.
    """
    # Load historical training data for feature computation context
    train_data = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
    train_data.columns = [c.lower() for c in train_data.columns]

    # Normalize timezones (historical is tz-naive UTC, Alpaca is tz-aware)
    if train_data.index.tz is None and ohlcv_4h.index.tz is not None:
        ohlcv_4h = ohlcv_4h.tz_localize(None)
    elif train_data.index.tz is not None and ohlcv_4h.index.tz is None:
        ohlcv_4h = ohlcv_4h.tz_localize(train_data.index.tz)

    # Combine training data with recent bars (dedup)
    combined = pd.concat([train_data, ohlcv_4h]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]

    # Compute features on full history
    features = compute_features(combined, interval="4h", include_asymmetry=True, window_preset="v3")

    # Standardize using the FROZEN scaler from the validated model
    # (not recomputed from current data)
    logger.info("Layer 1: Loading frozen HMM model...")
    detector = BTCRegimeDetector()
    if not FROZEN_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Frozen model not found at {FROZEN_MODEL_PATH}. "
            "Cannot run paper trading without a validated frozen model. "
            "Train one with scripts/train_hmm.py and save it."
        )
    detector.load(FROZEN_MODEL_PATH)
    logger.info(f"  Loaded model trained on {detector.training_dates[0]} to {detector.training_dates[1]}")
    logger.info(f"  State labels: {detector.state_labels}")

    # Use the scaler from the frozen model
    frozen_means = detector.scaler_means
    frozen_stds = detector.scaler_stds
    feat_cols = FEATURES
    for col in feat_cols:
        features[f"{col}_z"] = (features[col] - frozen_means[col]) / frozen_stds[col]
    features.attrs["scaler_means"] = frozen_means
    features.attrs["scaler_stds"] = frozen_stds

    # Predict with asymmetric transitions using the frozen model
    pred = detector.predict_filtered(
        features,
        risk_on_threshold=0.95, risk_on_bars=3,
        risk_off_threshold=0.70, risk_off_bars=1,
        neutral_threshold=0.85, neutral_bars=2,
        min_hold_bars=18, crash_threshold=0.95,
    )

    # Attach high/low for circuit breaker
    pred["high"] = combined.loc[pred.index, "high"]
    pred["low"] = combined.loc[pred.index, "low"]

    # Layer 3: Confidence floor
    pred["confidence"] = pred["confidence"].clip(lower=CONFIDENCE_FLOOR)

    # Layer 2: Macro overlay
    logger.info("Layer 2: Computing macro signals...")
    funding = pd.read_parquet(ROOT / "data" / "funding_rate.parquet")
    spy = pd.read_parquet(ROOT / "data" / "spy_daily.parquet")
    uup = pd.read_parquet(ROOT / "data" / "uup_daily.parquet")

    btc_daily = combined.resample("1D").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
    }).dropna()

    macro = MacroOverlay()
    macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
    daily_ceiling = macro_signals["leverage_ceiling"]

    # Get current bar values
    latest_idx = pred.index[-1]
    current_regime = pred.loc[latest_idx, "regime"]
    current_confidence = pred.loc[latest_idx, "confidence"]
    current_price = combined.loc[latest_idx, "close"]

    # Position sizing
    sizer = PositionSizer()
    
    # Check circuit breaker on recent data
    cb = VolCircuitBreaker(
        vol_threshold_sigma=CB_SIGMA,
        lookback_periods=CB_LOOKBACK,
        parkinson_lookback=CB_PARKINSON_LOOKBACK,
        cooldown_hours=24,
        half_lev_hours=24,
    )
    recent_returns = pred["log_return"].iloc[-CB_LOOKBACK:]
    cb_result = cb.check(
        recent_returns,
        high=pred["high"].iloc[-CB_LOOKBACK:],
        low=pred["low"].iloc[-CB_LOOKBACK:],
    )
    cb_cooldown, cb_phase = cb.is_in_cooldown(latest_idx.to_pydatetime() if hasattr(latest_idx, 'to_pydatetime') else latest_idx)

    scalar = sizer.get_scalar(current_regime, current_confidence, cb_cooldown, cb_phase)
    target_leverage = sizer.get_leverage(scalar)

    # Apply macro ceiling
    latest_date = latest_idx.normalize() if hasattr(latest_idx, 'normalize') else pd.Timestamp(latest_idx).normalize()
    if latest_date in daily_ceiling.index:
        ceiling = daily_ceiling.loc[latest_date]
        target_leverage = min(target_leverage, ceiling)
    
    # Get macro state for logging
    macro_state = "unknown"
    macro_score_val = None
    if latest_date in macro_signals.index:
        macro_score_val = float(macro_signals.loc[latest_date, "composite_score"]) if "composite_score" in macro_signals.columns else None
        macro_state = macro_signals.loc[latest_date, "macro_regime"] if "macro_regime" in macro_signals.columns else "unknown"

    # ── Diagnostic logging ───────────────────────────────────────────
    # Log per-bar: raw features, z-scores, emission log-likelihoods per state,
    # posterior probabilities, and final regime call.
    _log_diagnostics(
        detector=detector,
        features=features,
        pred=pred,
        latest_idx=latest_idx,
        current_price=current_price,
        current_regime=current_regime,
        current_confidence=current_confidence,
        target_leverage=target_leverage,
        macro_state=macro_state,
        macro_score=macro_score_val,
        macro_ceiling=float(daily_ceiling.iloc[-1]) if len(daily_ceiling) > 0 else 1.5,
        cb_phase=cb_phase,
    )

    return {
        "timestamp": str(latest_idx),
        "price": float(current_price),
        "regime": current_regime,
        "confidence": float(current_confidence),
        "scalar": float(scalar),
        "target_leverage": float(target_leverage),
        "cb_triggered": bool(cb_result.get("triggered", False)),
        "cb_phase": cb_phase,
        "macro_state": str(macro_state),
        "macro_ceiling": float(daily_ceiling.iloc[-1]) if len(daily_ceiling) > 0 else 1.5,
    }


def _log_diagnostics(
    detector: BTCRegimeDetector,
    features: pd.DataFrame,
    pred: pd.DataFrame,
    latest_idx,
    current_price: float,
    current_regime: str,
    current_confidence: float,
    target_leverage: float,
    macro_state: str,
    macro_score: float | None,
    macro_ceiling: float,
    cb_phase: str,
):
    """Log detailed per-bar diagnostics for regime call auditability.
    
    Logs to data/diagnostic_log.jsonl:
    - Raw feature values (real_vol, trend_strength, vol_ratio, signed_momentum)
    - Z-scored features (using frozen scaler)
    - Per-state emission log-likelihoods from the HMM Gaussians
    - Posterior probabilities for each state
    - Raw vs filtered regime call
    - Macro overlay score and ceiling
    """
    from scipy.stats import multivariate_normal

    feat_cols = FEATURES
    feat_cols_z = detector.feature_cols_z

    # Raw feature values for current bar
    raw_features = {}
    for col in feat_cols:
        if col in features.columns:
            raw_features[col] = float(features.loc[latest_idx, col])

    # Z-scored feature values
    z_features = {}
    for col in feat_cols_z:
        if col in features.columns:
            z_features[col] = float(features.loc[latest_idx, col])

    # Current feature vector
    x = np.array([z_features.get(col, 0.0) for col in feat_cols_z])

    # Per-state emission log-likelihoods
    emission_ll = {}
    model = detector.model
    for s in range(detector.n_states):
        label = detector.state_labels.get(s, f"state_{s}")
        mean = model.means_[s]
        cov = model.covars_[s]
        try:
            ll = float(multivariate_normal.logpdf(x, mean=mean, cov=cov))
        except Exception:
            ll = float("nan")
        emission_ll[label] = ll

    # Posterior probabilities
    posteriors = {}
    for s in range(detector.n_states):
        label = detector.state_labels.get(s, f"state_{s}")
        col = f"prob_{label}"
        if col in pred.columns:
            posteriors[label] = float(pred.loc[latest_idx, col])

    # Raw regime (before asymmetric filter)
    raw_regime = pred.loc[latest_idx, "regime_raw"] if "regime_raw" in pred.columns else current_regime

    diag_entry = {
        "timestamp": str(latest_idx),
        "price": current_price,
        "raw_features": raw_features,
        "z_features": z_features,
        "emission_log_likelihood": emission_ll,
        "posteriors": posteriors,
        "raw_regime": raw_regime,
        "filtered_regime": current_regime,
        "confidence": current_confidence,
        "target_leverage": target_leverage,
        "macro_state": macro_state,
        "macro_score": macro_score,
        "macro_ceiling": macro_ceiling,
        "cb_phase": cb_phase,
        "model_training_dates": list(detector.training_dates),
    }

    append_log(DIAGNOSTIC_LOG, diag_entry)
    logger.info(f"  Diagnostics: regime_raw={raw_regime}, filtered={current_regime}, "
                f"conf={current_confidence:.3f}, "
                f"emission_ll={{{', '.join(f'{k}:{v:.1f}' for k, v in emission_ll.items())}}}")


# ── Step 3: Execute trades ───────────────────────────────────────────────

def get_current_position(trading_client) -> dict:
    """Get current BTC position from Alpaca."""
    try:
        positions = trading_client.get_all_positions()
        for pos in positions:
            if pos.symbol == "BTC/USD" or pos.symbol == "BTCUSD":
                return {
                    "qty": float(pos.qty),
                    "market_value": float(pos.market_value),
                    "avg_entry": float(pos.avg_entry_price),
                    "unrealized_pl": float(pos.unrealized_pl),
                    "side": pos.side,
                }
    except Exception as e:
        logger.warning(f"Error fetching positions: {e}")
    return {"qty": 0.0, "market_value": 0.0, "avg_entry": 0.0, "unrealized_pl": 0.0, "side": "flat"}


def get_account_equity(trading_client) -> float:
    """Get account equity allocated to BTC-Alpha.
    
    Since this paper account is shared with Alpha Engine (equities),
    we use non_marginable_buying_power for crypto to avoid competing
    for the same capital. As a safety measure, we also cap at a 
    configurable allocation ceiling.
    """
    account = trading_client.get_account()
    # For crypto on shared account: use cash minus equity positions
    # Alpaca separates crypto buying power from equity margin
    cash = float(account.cash)
    # Also check existing BTC position value (it's our capital too)
    btc_pos = get_current_position(trading_client)
    btc_value = btc_pos["market_value"]
    # Our allocated capital = cash available + existing BTC position
    # But cap it so we don't consume Alpha Engine's capital
    allocated = min(cash + btc_value, BTC_ALPHA_ALLOCATION)
    return allocated


def execute_rebalance(
    trading_client,
    target_leverage: float,
    pipeline: dict,
    state: dict,
    dry_run: bool = True,
) -> dict:
    """Adjust BTC position to match target leverage.
    
    Returns trade details dict.
    """
    from alpaca.trading.requests import MarketOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce

    equity = get_account_equity(trading_client)
    current = get_current_position(trading_client)
    price = pipeline["price"]

    # Portfolio stop-loss check
    if state.get("peak_equity_usd") is None:
        state["peak_equity_usd"] = equity
    else:
        state["peak_equity_usd"] = max(state["peak_equity_usd"], equity)
    
    peak = state["peak_equity_usd"]
    dd = (equity - peak) / peak if peak > 0 else 0

    if state.get("stoploss_flat_until"):
        flat_until = datetime.fromisoformat(state["stoploss_flat_until"])
        if datetime.now(timezone.utc) < flat_until:
            logger.warning(f"Portfolio stop-loss active until {flat_until}. Forcing flat.")
            target_leverage = 0.0
        else:
            logger.info("Portfolio stop-loss cooldown expired. Resuming normal operation.")
            state["stoploss_flat_until"] = None

    if dd < STOPLOSS_DD_THRESHOLD and state.get("stoploss_flat_until") is None:
        from datetime import timedelta
        flat_until = datetime.now(timezone.utc) + timedelta(days=STOPLOSS_COOLDOWN_DAYS)
        state["stoploss_flat_until"] = flat_until.isoformat()
        target_leverage = 0.0
        logger.critical(f"PORTFOLIO STOP-LOSS TRIGGERED! DD={dd:.1%}. Flat until {flat_until}")

    # Target position
    target_value = equity * target_leverage
    target_qty = target_value / price if price > 0 else 0
    current_value = current["market_value"]
    current_qty = current["qty"]

    delta_value = target_value - current_value
    delta_qty = abs(delta_value) / price if price > 0 else 0

    trade_info = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "equity": equity,
        "peak_equity": peak,
        "drawdown": dd,
        "price": price,
        "regime": pipeline["regime"],
        "confidence": pipeline["confidence"],
        "target_leverage": target_leverage,
        "current_value": current_value,
        "target_value": target_value,
        "delta_value": delta_value,
        "delta_qty": delta_qty,
        "cb_phase": pipeline["cb_phase"],
        "macro_state": pipeline["macro_state"],
        "dry_run": dry_run,
        "action": "none",
    }

    # Skip tiny trades
    if abs(delta_value) < MIN_TRADE_SIZE_USD:
        logger.info(f"Delta ${delta_value:.2f} below minimum ${MIN_TRADE_SIZE_USD}. No trade.")
        trade_info["action"] = "skip_below_minimum"
        return trade_info

    if dry_run:
        side = "buy" if delta_value > 0 else "sell"
        logger.info(f"[DRY RUN] Would {side} {delta_qty:.6f} BTC (${abs(delta_value):.2f})")
        trade_info["action"] = f"dry_run_{side}"
        return trade_info

    # Execute
    try:
        if delta_value > 0:
            # Buy more BTC
            order = trading_client.submit_order(
                MarketOrderRequest(
                    symbol=ALPACA_SYMBOL,
                    notional=round(abs(delta_value), 2),
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.GTC,
                )
            )
            trade_info["action"] = "buy"
            trade_info["order_id"] = str(order.id)
            logger.info(f"BUY order submitted: ${abs(delta_value):.2f} of BTC (order {order.id})")
        else:
            # Sell BTC
            order = trading_client.submit_order(
                MarketOrderRequest(
                    symbol=ALPACA_SYMBOL,
                    notional=round(abs(delta_value), 2),
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.GTC,
                )
            )
            trade_info["action"] = "sell"
            trade_info["order_id"] = str(order.id)
            logger.info(f"SELL order submitted: ${abs(delta_value):.2f} of BTC (order {order.id})")

    except Exception as e:
        trade_info["action"] = "error"
        trade_info["error"] = str(e)
        logger.error(f"Order failed: {e}")

    return trade_info


# ── Step 4: Show status ─────────────────────────────────────────────────

def show_status():
    """Display current position and last regime call."""
    from alpaca.trading.client import TradingClient
    key, secret = load_alpaca_credentials()
    client = TradingClient(key, secret, paper=True)

    equity = get_account_equity(client)
    position = get_current_position(client)
    state = load_state()

    print("=" * 60)
    print("BTC-Alpha Paper Trading Status")
    print("=" * 60)
    print(f"Account Equity:  ${equity:,.2f}")
    print(f"BTC Position:    {position['qty']:.6f} BTC (${position['market_value']:,.2f})")
    print(f"Unrealized P&L:  ${position['unrealized_pl']:,.2f}")
    print(f"Peak Equity:     ${state.get('peak_equity_usd', 'N/A')}")
    print(f"Stop-Loss Until: {state.get('stoploss_flat_until', 'None')}")
    print("-" * 60)
    print(f"Last Run:        {state.get('last_run', 'Never')}")
    print(f"Last Regime:     {state.get('last_regime', 'N/A')}")
    print(f"Last Leverage:   {state.get('last_leverage', 'N/A')}")
    print(f"Last Confidence: {state.get('last_confidence', 'N/A')}")
    print(f"Run Count:       {state.get('run_count', 0)}")
    print("=" * 60)


# ── Simulation Mode ──────────────────────────────────────────────────────

SIM_INITIAL_CAPITAL = 40_000.0

def load_sim_state() -> dict:
    """Load simulation state."""
    if SIM_STATE_FILE.exists():
        with open(SIM_STATE_FILE) as f:
            return json.load(f)
    return {
        "initial_capital": SIM_INITIAL_CAPITAL,
        "cash": SIM_INITIAL_CAPITAL,
        "btc_qty": 0.0,
        "entry_price": 0.0,
        "peak_equity": SIM_INITIAL_CAPITAL,
        "stoploss_flat_until": None,
        "last_run": None,
        "run_count": 0,
        "trades": [],
    }


def save_sim_state(state: dict):
    """Persist simulation state."""
    SIM_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SIM_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def run_simulation(args):
    """Self-tracked paper trading — no broker needed."""
    print("=" * 65)
    print("BTC-Alpha Paper Trading — SIMULATION")
    print(f"Time: {datetime.now(timezone.utc).isoformat()}")
    print("=" * 65)

    sim = load_sim_state()

    # Freshness gate
    if not args.force and sim.get("last_run"):
        last_run = datetime.fromisoformat(sim["last_run"])
        if last_run.tzinfo is None:
            last_run = last_run.replace(tzinfo=timezone.utc)
        hours_since = (datetime.now(timezone.utc) - last_run).total_seconds() / 3600
        if hours_since < MIN_REBALANCE_HOURS:
            print(f"⏭️  Skipping — last run {hours_since:.1f}h ago")
            return

    # Step 1: Fetch data
    print("\n--- Step 1: Fetch 4H Data ---")
    try:
        ohlcv_4h = fetch_latest_4h_bars(lookback_days=120)
    except Exception as e:
        logger.error(f"Data fetch failed: {e}")
        traceback.print_exc()
        return

    # Step 2: Pipeline
    print("\n--- Step 2: Regime Pipeline (L1→L2→L3) ---")
    try:
        pipeline = run_regime_pipeline(ohlcv_4h)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        traceback.print_exc()
        return

    price = pipeline["price"]
    target_leverage = pipeline["target_leverage"]

    print(f"  Price:       ${price:,.2f}")
    print(f"  Regime:      {pipeline['regime']}")
    print(f"  Confidence:  {pipeline['confidence']:.3f}")
    print(f"  CB Phase:    {pipeline['cb_phase']}")
    print(f"  Macro:       {pipeline['macro_state']} (ceiling={pipeline['macro_ceiling']:.2f}x)")
    print(f"  → Leverage:  {target_leverage:.2f}x")

    append_log(REGIME_LOG, pipeline)

    # Step 3: Simulate execution
    print("\n--- Step 3: Simulate Execution ---")

    # Current equity = cash + BTC market value
    btc_value = sim["btc_qty"] * price
    equity = sim["cash"] + btc_value

    # Update peak / check stop-loss
    sim["peak_equity"] = max(sim.get("peak_equity", equity), equity)
    dd = (equity - sim["peak_equity"]) / sim["peak_equity"] if sim["peak_equity"] > 0 else 0

    if sim.get("stoploss_flat_until"):
        flat_until = datetime.fromisoformat(sim["stoploss_flat_until"])
        if datetime.now(timezone.utc) < flat_until:
            logger.warning(f"Stop-loss active until {flat_until}. Forcing flat.")
            target_leverage = 0.0
        else:
            sim["stoploss_flat_until"] = None

    if dd < STOPLOSS_DD_THRESHOLD and sim.get("stoploss_flat_until") is None:
        from datetime import timedelta
        flat_until = datetime.now(timezone.utc) + timedelta(days=STOPLOSS_COOLDOWN_DAYS)
        sim["stoploss_flat_until"] = flat_until.isoformat()
        target_leverage = 0.0
        logger.critical(f"STOP-LOSS TRIGGERED! DD={dd:.1%}. Flat until {flat_until}")

    # Target position
    target_btc_value = equity * target_leverage
    target_btc_qty = target_btc_value / price if price > 0 else 0
    delta_qty = target_btc_qty - sim["btc_qty"]
    delta_value = delta_qty * price

    trade_info = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "simulate",
        "price": price,
        "equity": equity,
        "cash": sim["cash"],
        "btc_qty_before": sim["btc_qty"],
        "btc_qty_after": target_btc_qty,
        "delta_qty": delta_qty,
        "delta_value": delta_value,
        "target_leverage": target_leverage,
        "regime": pipeline["regime"],
        "confidence": pipeline["confidence"],
        "macro_state": pipeline["macro_state"],
        "drawdown": dd,
    }

    if abs(delta_value) < MIN_TRADE_SIZE_USD:
        print(f"  Delta ${delta_value:.2f} below minimum. No trade.")
        trade_info["action"] = "skip_below_minimum"
    elif delta_qty > 0:
        # Simulated buy
        cost = delta_qty * price
        sim["cash"] -= cost
        sim["btc_qty"] = target_btc_qty
        sim["entry_price"] = price if sim["btc_qty"] == target_btc_qty else sim.get("entry_price", price)
        trade_info["action"] = "sim_buy"
        print(f"  📈 SIM BUY {delta_qty:.6f} BTC (${cost:,.2f}) @ ${price:,.2f}")
    else:
        # Simulated sell
        proceeds = abs(delta_qty) * price
        sim["cash"] += proceeds
        sim["btc_qty"] = target_btc_qty
        trade_info["action"] = "sim_sell"
        print(f"  📉 SIM SELL {abs(delta_qty):.6f} BTC (${proceeds:,.2f}) @ ${price:,.2f}")

    append_log(TRADE_LOG, trade_info)

    # Update state
    sim["last_run"] = datetime.now(timezone.utc).isoformat()
    sim["run_count"] = sim.get("run_count", 0) + 1
    save_sim_state(sim)

    # Also update main state for status command
    state = load_state()
    state["last_run"] = sim["last_run"]
    state["last_regime"] = pipeline["regime"]
    state["last_leverage"] = target_leverage
    state["last_confidence"] = pipeline["confidence"]
    state["peak_equity_usd"] = sim["peak_equity"]
    state["run_count"] = sim["run_count"]
    save_state(state)

    # Summary
    new_btc_value = sim["btc_qty"] * price
    new_equity = sim["cash"] + new_btc_value
    pnl = new_equity - sim["initial_capital"]
    pnl_pct = pnl / sim["initial_capital"] * 100

    print(f"\n{'=' * 65}")
    print("SUMMARY")
    print(f"  Regime:     {pipeline['regime']} (conf={pipeline['confidence']:.3f})")
    print(f"  Leverage:   {target_leverage:.2f}x")
    print(f"  Action:     {trade_info.get('action', 'unknown')}")
    print(f"  Position:   {sim['btc_qty']:.6f} BTC (${new_btc_value:,.2f})")
    print(f"  Cash:       ${sim['cash']:,.2f}")
    print(f"  Equity:     ${new_equity:,.2f}")
    print(f"  P&L:        ${pnl:,.2f} ({pnl_pct:+.2f}%)")
    print(f"  Run #:      {sim['run_count']}")
    print(f"{'=' * 65}")


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="BTC-Alpha Paper Trading")
    parser.add_argument("--execute", action="store_true", help="Submit real orders (paper account)")
    parser.add_argument("--simulate", action="store_true", help="Self-tracked simulation (no broker)")
    parser.add_argument("--status", action="store_true", help="Show current position and regime")
    parser.add_argument("--force", action="store_true", help="Skip freshness check")
    args = parser.parse_args()

    if args.status:
        show_status()
        return

    if args.simulate:
        run_simulation(args)
        return

    dry_run = not args.execute
    mode = "LIVE PAPER" if args.execute else "DRY RUN"

    print("=" * 65)
    print(f"BTC-Alpha Paper Trading — {mode}")
    print(f"Time: {datetime.now(timezone.utc).isoformat()}")
    print("=" * 65)

    # ── Freshness gate ───────────────────────────────────────────────
    state = load_state()
    if not args.force and state.get("last_run"):
        last_run = datetime.fromisoformat(state["last_run"])
        if last_run.tzinfo is None:
            last_run = last_run.replace(tzinfo=timezone.utc)
        hours_since = (datetime.now(timezone.utc) - last_run).total_seconds() / 3600
        if hours_since < MIN_REBALANCE_HOURS:
            logger.info(f"Last run {hours_since:.1f}h ago (min {MIN_REBALANCE_HOURS}h). Skipping.")
            print(f"⏭️  Skipping — last run {hours_since:.1f}h ago")
            return

    # ── Step 1: Fetch data ───────────────────────────────────────────
    print("\n--- Step 1: Fetch 4H Data ---")
    try:
        ohlcv_4h = fetch_latest_4h_bars(lookback_days=120)
    except Exception as e:
        logger.error(f"Data fetch failed: {e}")
        traceback.print_exc()
        return

    # ── Step 2: Run pipeline ─────────────────────────────────────────
    print("\n--- Step 2: Regime Pipeline (L1→L2→L3) ---")
    try:
        pipeline = run_regime_pipeline(ohlcv_4h)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        traceback.print_exc()
        return

    print(f"  Price:       ${pipeline['price']:,.2f}")
    print(f"  Regime:      {pipeline['regime']}")
    print(f"  Confidence:  {pipeline['confidence']:.3f}")
    print(f"  CB Phase:    {pipeline['cb_phase']}")
    print(f"  Macro:       {pipeline['macro_state']} (ceiling={pipeline['macro_ceiling']:.2f}x)")
    print(f"  → Leverage:  {pipeline['target_leverage']:.2f}x")

    # Log regime call
    append_log(REGIME_LOG, pipeline)

    # ── Step 3: Execute ──────────────────────────────────────────────
    print(f"\n--- Step 3: Execute ({mode}) ---")
    try:
        from alpaca.trading.client import TradingClient
        key, secret = load_alpaca_credentials()
        trading_client = TradingClient(key, secret, paper=True)

        trade = execute_rebalance(
            trading_client, pipeline["target_leverage"], pipeline, state, dry_run=dry_run,
        )
    except Exception as e:
        logger.error(f"Execution failed: {e}")
        traceback.print_exc()
        trade = {"action": "error", "error": str(e)}

    # Log trade
    append_log(TRADE_LOG, trade)

    # ── Step 4: Update state ─────────────────────────────────────────
    state["last_run"] = datetime.now(timezone.utc).isoformat()
    state["last_regime"] = pipeline["regime"]
    state["last_leverage"] = pipeline["target_leverage"]
    state["last_confidence"] = pipeline["confidence"]
    state["run_count"] = state.get("run_count", 0) + 1
    save_state(state)

    # ── Summary ──────────────────────────────────────────────────────
    print(f"\n{'=' * 65}")
    print("SUMMARY")
    print(f"  Regime:     {pipeline['regime']} (conf={pipeline['confidence']:.3f})")
    print(f"  Leverage:   {pipeline['target_leverage']:.2f}x")
    print(f"  Action:     {trade.get('action', 'unknown')}")
    if "delta_value" in trade:
        print(f"  Delta:      ${trade['delta_value']:,.2f}")
    if "equity" in trade:
        print(f"  Equity:     ${trade['equity']:,.2f}")
    print(f"  Run #:      {state['run_count']}")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
