#!/usr/bin/env python3
"""BTC-Alpha Intra-Bar Price Watcher — real-time circuit breaker.

Runs between 4H HMM updates to catch rapid moves the model can't see.
Uses Alpaca crypto feed (free, real-time, no auth needed).

Thresholds:
  - ALERT at 3% drawdown from session peak
  - CRITICAL at 5% drawdown from session peak (would flatten in live mode)

Usage:
    python scripts/price_watcher.py              # Check and alert
    python scripts/price_watcher.py --status     # Show current state
    python scripts/price_watcher.py --reset      # Reset peak tracking
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# --- Config ---
ALERT_DRAWDOWN_PCT = 0.03      # 3% from peak → alert
CRITICAL_DRAWDOWN_PCT = 0.05   # 5% from peak → critical (flatten in live)
WATCHER_STATE_FILE = Path(__file__).parent.parent / "data" / "watcher_state.json"
PAPER_TRADE_STATE = Path(__file__).parent.parent / "data" / "paper_trade_state.json"


def get_btc_price() -> float:
    """Fetch real-time BTC/USD mid price from Alpaca."""
    from alpaca.data.historical import CryptoHistoricalDataClient
    from alpaca.data.requests import CryptoLatestQuoteRequest

    client = CryptoHistoricalDataClient()
    quote = client.get_crypto_latest_quote(
        CryptoLatestQuoteRequest(symbol_or_symbols="BTC/USD")
    )
    q = quote["BTC/USD"]
    bid = float(q.bid_price)
    ask = float(q.ask_price)
    return (bid + ask) / 2


def load_state() -> dict:
    """Load watcher state from disk."""
    if WATCHER_STATE_FILE.exists():
        with open(WATCHER_STATE_FILE) as f:
            return json.load(f)
    return {}


def save_state(state: dict) -> None:
    """Persist watcher state."""
    WATCHER_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(WATCHER_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def load_paper_trade_state() -> dict:
    """Load the main paper trade state."""
    if PAPER_TRADE_STATE.exists():
        with open(PAPER_TRADE_STATE) as f:
            return json.load(f)
    return {}


def check(verbose: bool = True) -> dict:
    """Run a price check and return status.

    Returns:
        {
            "price": float,
            "peak": float,
            "drawdown_pct": float,
            "level": "ok" | "alert" | "critical",
            "regime": str,
            "leverage": float,
            "position_btc": float,
            "equity_estimate": float,
            "message": str,
        }
    """
    price = get_btc_price()
    state = load_state()
    pt_state = load_paper_trade_state()

    regime = pt_state.get("last_regime", "unknown")
    leverage = pt_state.get("last_leverage", 0)

    # Track session peak (reset when regime changes or manually)
    last_regime = state.get("last_regime")
    peak = state.get("session_peak", price)

    if last_regime != regime:
        # Regime changed — reset peak tracking
        peak = price
        state["regime_changed_at"] = datetime.now(timezone.utc).isoformat()

    # Update peak
    if price > peak:
        peak = price

    drawdown_pct = (peak - price) / peak if peak > 0 else 0

    # Determine alert level
    if drawdown_pct >= CRITICAL_DRAWDOWN_PCT:
        level = "critical"
    elif drawdown_pct >= ALERT_DRAWDOWN_PCT:
        level = "alert"
    else:
        level = "ok"

    # Estimate current equity
    position_btc = 0
    entry_price = pt_state.get("last_entry_price", 0)
    if leverage > 0 and regime == "bull":
        # Rough estimate: initial equity * (1 + leverage * price_change_pct)
        peak_equity = pt_state.get("peak_equity_usd", 40000)
        # Use position from last run if available
        position_btc = peak_equity * leverage / peak if peak > 0 else 0

    equity_estimate = 40000 + (position_btc * (price - 73000))  # rough baseline

    # Build message
    if level == "critical":
        message = (
            f"🚨 CRITICAL: BTC ${price:,.2f} — down {drawdown_pct*100:.1f}% from peak ${peak:,.2f}. "
            f"Regime: {regime}, leverage: {leverage}x. "
            f"In live mode this would FLATTEN the position."
        )
    elif level == "alert":
        message = (
            f"⚠️ ALERT: BTC ${price:,.2f} — down {drawdown_pct*100:.1f}% from peak ${peak:,.2f}. "
            f"Regime: {regime}, leverage: {leverage}x. Watching closely."
        )
    else:
        message = (
            f"✅ BTC ${price:,.2f} — {drawdown_pct*100:.1f}% from peak ${peak:,.2f}. "
            f"Regime: {regime}, leverage: {leverage}x. All clear."
        )

    # Save state
    state.update({
        "session_peak": peak,
        "last_price": price,
        "last_check": datetime.now(timezone.utc).isoformat(),
        "last_regime": regime,
        "last_level": level,
        "last_drawdown_pct": round(drawdown_pct, 4),
        "checks_since_reset": state.get("checks_since_reset", 0) + 1,
    })

    # Track alert history
    if level != "ok":
        alerts = state.get("alerts", [])
        alerts.append({
            "time": datetime.now(timezone.utc).isoformat(),
            "price": price,
            "peak": peak,
            "drawdown_pct": round(drawdown_pct, 4),
            "level": level,
        })
        # Keep last 50 alerts
        state["alerts"] = alerts[-50:]

    save_state(state)

    if verbose:
        print(message)

    return {
        "price": price,
        "peak": peak,
        "drawdown_pct": round(drawdown_pct, 4),
        "level": level,
        "regime": regime,
        "leverage": leverage,
        "message": message,
    }


def show_status() -> None:
    """Print current watcher state."""
    state = load_state()
    if not state:
        print("No watcher state found. Run a check first.")
        return

    print(f"\n{'='*50}")
    print(f"  BTC-Alpha Price Watcher Status")
    print(f"{'='*50}")
    print(f"  Last price:    ${state.get('last_price', 0):,.2f}")
    print(f"  Session peak:  ${state.get('session_peak', 0):,.2f}")
    print(f"  Drawdown:      {state.get('last_drawdown_pct', 0)*100:.2f}%")
    print(f"  Level:         {state.get('last_level', 'unknown')}")
    print(f"  Regime:        {state.get('last_regime', 'unknown')}")
    print(f"  Last check:    {state.get('last_check', 'never')}")
    print(f"  Checks:        {state.get('checks_since_reset', 0)}")

    alerts = state.get("alerts", [])
    if alerts:
        print(f"\n  Recent alerts ({len(alerts)}):")
        for a in alerts[-5:]:
            print(f"    {a['time'][:19]} — {a['level'].upper()} "
                  f"${a['price']:,.2f} ({a['drawdown_pct']*100:.1f}% from ${a['peak']:,.2f})")
    print(f"{'='*50}\n")


def reset() -> None:
    """Reset peak tracking."""
    state = load_state()
    price = get_btc_price()
    state["session_peak"] = price
    state["checks_since_reset"] = 0
    state["alerts"] = []
    state["reset_at"] = datetime.now(timezone.utc).isoformat()
    save_state(state)
    print(f"Peak reset to current price: ${price:,.2f}")


def main():
    parser = argparse.ArgumentParser(description="BTC-Alpha Intra-Bar Price Watcher")
    parser.add_argument("--status", action="store_true", help="Show current state")
    parser.add_argument("--reset", action="store_true", help="Reset peak tracking")
    parser.add_argument("--quiet", action="store_true", help="Only print on alert/critical")
    args = parser.parse_args()

    if args.status:
        show_status()
        return

    if args.reset:
        reset()
        return

    result = check(verbose=not args.quiet)

    if args.quiet and result["level"] == "ok":
        pass  # Silent
    elif args.quiet:
        print(result["message"])

    # Exit code signals level: 0=ok, 1=alert, 2=critical
    if result["level"] == "critical":
        sys.exit(2)
    elif result["level"] == "alert":
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
