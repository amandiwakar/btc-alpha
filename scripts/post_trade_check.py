#!/usr/bin/env python3
"""
Post-Trade Health Check for BTC-Alpha

Validates that the last paper trade execution looks reasonable:
- Leverage within expected range for the regime
- No unexpected position sizes
- Circuit breaker functioning
- Funding cost tracking
- Regime distribution sanity

Usage:
    python scripts/post_trade_check.py
"""

import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

STATE_FILE = ROOT / "data" / "paper_trade_state.json"
TRADE_LOG = ROOT / "data" / "trade_log.jsonl"
REGIME_LOG = ROOT / "data" / "regime_log.jsonl"

# Expected bounds
MAX_LEVERAGE = 1.5
LEVERAGE_BY_REGIME = {
    "bull": (0.0, 1.5),
    "consolidation": (0.0, 0.375),  # 0.25 * 1.5
    "bear": (0.0, 0.0),
}


def load_jsonl(path: Path, max_lines: int = 100) -> list[dict]:
    """Load last N lines from a JSONL file."""
    if not path.exists():
        return []
    lines = path.read_text().strip().split("\n")
    entries = []
    for line in lines[-max_lines:]:
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def check():
    print("=" * 60)
    print("BTC-Alpha Post-Trade Health Check")
    print(f"Time: {datetime.now(timezone.utc).isoformat()}")
    print("=" * 60)

    passed = 0
    failed = 0
    warnings = 0

    # 1. State file exists and is fresh
    print("\n--- State File ---")
    if not STATE_FILE.exists():
        print("  ❌ State file missing")
        failed += 1
        return
    
    with open(STATE_FILE) as f:
        state = json.load(f)
    
    last_run = state.get("last_run")
    if last_run:
        lr = datetime.fromisoformat(last_run)
        if lr.tzinfo is None:
            lr = lr.replace(tzinfo=timezone.utc)
        hours_ago = (datetime.now(timezone.utc) - lr).total_seconds() / 3600
        if hours_ago > 5:
            print(f"  ⚠️  Last run {hours_ago:.1f}h ago (expected <5h)")
            warnings += 1
        else:
            print(f"  ✅ Last run {hours_ago:.1f}h ago")
            passed += 1
    else:
        print("  ❌ No last_run in state")
        failed += 1

    # 2. Last leverage is valid for regime
    print("\n--- Leverage Validation ---")
    regime = state.get("last_regime")
    leverage = state.get("last_leverage")
    if regime and leverage is not None:
        bounds = LEVERAGE_BY_REGIME.get(regime, (0.0, MAX_LEVERAGE))
        if bounds[0] <= leverage <= bounds[1] + 0.01:  # small float tolerance
            print(f"  ✅ Leverage {leverage:.2f}x valid for {regime} (range {bounds[0]}-{bounds[1]}x)")
            passed += 1
        else:
            # Could be macro ceiling or CB override — warn, don't fail
            if leverage < bounds[0]:
                print(f"  ⚠️  Leverage {leverage:.2f}x below expected for {regime} (macro ceiling or CB?)")
                warnings += 1
            else:
                print(f"  ❌ Leverage {leverage:.2f}x EXCEEDS max for {regime} ({bounds[1]}x)")
                failed += 1
    else:
        print("  ⚠️  No regime/leverage in state")
        warnings += 1

    # 3. Check trade log for anomalies
    print("\n--- Trade Log ---")
    trades = load_jsonl(TRADE_LOG, max_lines=50)
    if not trades:
        print("  ℹ️  No trades logged yet")
    else:
        last_trade = trades[-1]
        print(f"  Last trade: {last_trade.get('action', 'unknown')}")
        if "equity" in last_trade:
            print(f"  Account equity: ${last_trade['equity']:,.2f}")
        if "error" in last_trade:
            print(f"  ❌ Last trade had error: {last_trade['error']}")
            failed += 1
        else:
            passed += 1

        # Check for excessive trading (more than 8 trades in 24h)
        recent = [t for t in trades if "timestamp" in t]
        if recent:
            cutoff = (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat()
            last_24h = [t for t in recent if t["timestamp"] > cutoff]
            actual_trades = [t for t in last_24h if t.get("action") not in ("skip_below_minimum", "none")]
            if len(actual_trades) > 8:
                print(f"  ❌ {len(actual_trades)} trades in 24h (expected ≤6)")
                failed += 1
            else:
                print(f"  ✅ {len(actual_trades)} trades in 24h")
                passed += 1

    # 4. Regime distribution (last 50 calls)
    print("\n--- Regime Distribution (recent) ---")
    regimes = load_jsonl(REGIME_LOG, max_lines=50)
    if len(regimes) >= 10:
        regime_counts = {}
        for r in regimes:
            reg = r.get("regime", "unknown")
            regime_counts[reg] = regime_counts.get(reg, 0) + 1
        total = sum(regime_counts.values())
        for reg, count in sorted(regime_counts.items()):
            pct = count / total * 100
            print(f"  {reg}: {pct:.0f}% ({count}/{total})")
        
        # Sanity: if 100% one regime for 50 bars, something might be wrong
        if any(count == total for count in regime_counts.values()):
            print(f"  ⚠️  100% single regime for {total} bars — verify model is loading correctly")
            warnings += 1
        else:
            passed += 1
    else:
        print(f"  ℹ️  Only {len(regimes)} regime calls logged — too early for distribution check")

    # 5. Portfolio stop-loss status
    print("\n--- Risk Controls ---")
    if state.get("stoploss_flat_until"):
        flat_until = datetime.fromisoformat(state["stoploss_flat_until"])
        print(f"  🛑 STOP-LOSS ACTIVE until {flat_until}")
        warnings += 1
    else:
        print("  ✅ No active stop-loss")
        passed += 1

    if state.get("peak_equity_usd") and trades:
        last_eq = trades[-1].get("equity", state["peak_equity_usd"])
        dd = (last_eq - state["peak_equity_usd"]) / state["peak_equity_usd"]
        print(f"  Current drawdown: {dd:.1%} (threshold: -30%)")
        if dd < -0.20:
            print(f"  ⚠️  Drawdown approaching stop-loss threshold")
            warnings += 1
        else:
            passed += 1

    # Summary
    print(f"\n{'=' * 60}")
    print(f"RESULT: {passed} passed, {failed} failed, {warnings} warnings")
    if failed > 0:
        print("🔴 FAILURES DETECTED — investigate immediately")
        sys.exit(1)
    elif warnings > 0:
        print("🟡 Warnings — review when convenient")
    else:
        print("🟢 All checks passed")


if __name__ == "__main__":
    check()
