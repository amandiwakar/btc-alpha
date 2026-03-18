#!/usr/bin/env python3
"""
Fetch Layer 2 macro overlay data:
  1. BTC funding rate history (Gate.io via ccxt, 8h intervals, 2021+)
  2. SPY daily bars (Alpaca, for BTC-SPX correlation)
  3. DXY proxy via UUP ETF (Alpaca)

Outputs:
  data/funding_rate.parquet — 8h funding rates
  data/spy_daily.parquet — SPY daily OHLCV
  data/uup_daily.parquet — UUP (dollar ETF) daily OHLCV
"""
import sys
from pathlib import Path
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd


def fetch_funding_rates():
    """Fetch BTC/USDT perpetual funding rates from Gate.io (2021+)."""
    import ccxt

    print("Fetching BTC funding rates from Gate.io...")
    gate = ccxt.gate({'enableRateLimit': True})

    all_records = []
    since = int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    batch = 0

    while True:
        data = gate.fetch_funding_rate_history('BTC/USDT:USDT', since=since, limit=1000)
        if not data:
            break
        all_records.extend(data)
        last_ts = data[-1]['timestamp']
        since = last_ts + 1
        batch += 1
        if batch % 10 == 0:
            earliest = data[0]['datetime'][:10]
            latest = data[-1]['datetime'][:10]
            print(f"  Batch {batch}: {len(all_records)} records, {earliest} to {latest}")
        time.sleep(0.1)

    if not all_records:
        print("  ERROR: No funding rate data fetched!")
        return

    df = pd.DataFrame(all_records)
    df['timestamp'] = pd.to_datetime(df['datetime'])
    df = df.set_index('timestamp').sort_index()
    df = df[['fundingRate']].rename(columns={'fundingRate': 'funding_rate'})
    df = df[~df.index.duplicated(keep='first')]

    out = ROOT / "data" / "funding_rate.parquet"
    df.to_parquet(out)
    print(f"  Saved: {out} ({len(df)} records, {df.index[0]} to {df.index[-1]})")
    return df


def _get_alpaca_keys():
    """Load Alpaca API keys from alpha-engine config or env vars."""
    import os, yaml
    # Try alpha-engine config first
    ae_config = Path(__file__).resolve().parent.parent.parent / "alpha-engine" / "config.yaml"
    if ae_config.exists():
        with open(ae_config) as f:
            cfg = yaml.safe_load(f)
        alpaca = cfg.get("alpaca", {})
        return alpaca.get("api_key"), alpaca.get("api_secret")
    return (
        os.environ.get("APCA_API_KEY_ID", os.environ.get("ALPACA_API_KEY")),
        os.environ.get("APCA_API_SECRET_KEY", os.environ.get("ALPACA_SECRET_KEY")),
    )


def _fetch_equity_yf(symbol: str, filename: str):
    """Fetch daily bars from Yahoo Finance."""
    import yfinance as yf

    print(f"\nFetching {symbol} daily bars from Yahoo Finance...")
    ticker = yf.Ticker(symbol)
    df = ticker.history(start="2021-01-01", end="2026-03-13", interval="1d")
    df.columns = [c.lower() for c in df.columns]
    df.index = pd.to_datetime(df.index).tz_localize(None)

    out = ROOT / "data" / filename
    df.to_parquet(out)
    print(f"  Saved: {out} ({len(df)} bars, {df.index[0].date()} to {df.index[-1].date()})")
    return df


def fetch_spy_daily():
    return _fetch_equity_yf("SPY", "spy_daily.parquet")


def fetch_uup_daily():
    return _fetch_equity_yf("UUP", "uup_daily.parquet")


if __name__ == "__main__":
    fetch_funding_rates()
    fetch_spy_daily()
    fetch_uup_daily()
    print("\nDone. All Layer 2 data fetched.")
