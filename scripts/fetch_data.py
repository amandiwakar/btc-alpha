"""Fetch and save BTC OHLCV data."""
import sys
sys.path.insert(0, "/Users/amandiwakar/.openclaw/workspace/btc-alpha")

from btc_alpha.data.feeds import fetch_btc_ohlcv

df = fetch_btc_ohlcv(start="2020-01-01")
df.to_parquet("data/btc_ohlcv.parquet")
print(f"Saved {len(df)} rows to data/btc_ohlcv.parquet")
print(f"Date range: {df.index[0]} to {df.index[-1]}")
print(df.tail())
