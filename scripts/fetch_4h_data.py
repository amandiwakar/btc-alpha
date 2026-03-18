#!/usr/bin/env python3
"""
Fetch BTC 1-hour bars from Alpaca and resample to 4-hour bars.

Alpaca crypto data starts ~2021-01-01. Fetches in monthly chunks to
avoid API limits, resamples 1H→4H using standard OHLCV aggregation,
and saves to parquet.

Usage:
    .venv/bin/python3 scripts/fetch_4h_data.py
"""
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SYMBOL = "BTC/USD"
START = datetime(2021, 1, 1)
END = datetime.now()
OUTPUT_1H = ROOT / "data" / "btc_1h.parquet"
OUTPUT_4H = ROOT / "data" / "btc_4h.parquet"


def fetch_1h_bars() -> pd.DataFrame:
    """Fetch 1-hour BTC bars from Alpaca in monthly chunks."""
    client = CryptoHistoricalDataClient()
    all_bars = []

    current = START
    while current < END:
        chunk_end = min(current + timedelta(days=30), END)
        print(f"  Fetching {current.date()} to {chunk_end.date()}...", end="", flush=True)

        req = CryptoBarsRequest(
            symbol_or_symbols=[SYMBOL],
            timeframe=TimeFrame(1, TimeFrameUnit.Hour),
            start=current,
            end=chunk_end,
        )
        bars = client.get_crypto_bars(req)
        df = bars.df

        if not df.empty:
            # Drop symbol level from multi-index
            if isinstance(df.index, pd.MultiIndex):
                df = df.droplevel("symbol")
            all_bars.append(df)
            print(f" {len(df)} bars")
        else:
            print(" 0 bars")

        current = chunk_end

    if not all_bars:
        raise RuntimeError("No bars fetched from Alpaca")

    result = pd.concat(all_bars).sort_index()
    result = result[~result.index.duplicated(keep="first")]

    # Convert timezone-aware to UTC naive for consistency
    if result.index.tz is not None:
        result.index = result.index.tz_convert("UTC").tz_localize(None)

    result.index.name = "timestamp"
    return result


def resample_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Resample 1H bars to 4H using standard OHLCV aggregation."""
    df_4h = df_1h.resample("4h").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "trade_count": "sum",
        "vwap": "mean",  # approximate
    }).dropna(subset=["close"])

    df_4h.index.name = "timestamp"
    return df_4h


def main():
    print("=" * 60)
    print("BTC 4H Data Fetch (Alpaca Crypto)")
    print("=" * 60)

    # Step 1: Fetch 1H bars
    print(f"\nFetching 1H bars from {START.date()} to {END.date()}...")
    df_1h = fetch_1h_bars()
    print(f"\n1H bars: {len(df_1h)} ({df_1h.index[0]} to {df_1h.index[-1]})")

    # Save 1H
    OUTPUT_1H.parent.mkdir(parents=True, exist_ok=True)
    df_1h.to_parquet(OUTPUT_1H)
    print(f"Saved 1H bars to {OUTPUT_1H}")

    # Step 2: Resample to 4H
    print("\nResampling 1H → 4H...")
    df_4h = resample_to_4h(df_1h)
    print(f"4H bars: {len(df_4h)} ({df_4h.index[0]} to {df_4h.index[-1]})")

    # Save 4H
    df_4h.to_parquet(OUTPUT_4H)
    print(f"Saved 4H bars to {OUTPUT_4H}")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"SUMMARY")
    print(f"{'=' * 60}")
    print(f"  1H bars: {len(df_1h)} ({df_1h.index[0].date()} to {df_1h.index[-1].date()})")
    print(f"  4H bars: {len(df_4h)} ({df_4h.index[0].date()} to {df_4h.index[-1].date()})")
    print(f"  Files: {OUTPUT_1H}, {OUTPUT_4H}")
    print(f"\n  NOTE: Alpaca crypto data starts 2021-01-01.")
    print(f"  Existing daily data (btc_ohlcv.parquet) covers 2020-01-01+.")
    print(f"  2020 data (incl. COVID crash) not available at 4H resolution.")


if __name__ == "__main__":
    main()
