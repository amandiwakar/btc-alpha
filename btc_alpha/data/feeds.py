"""BTC OHLCV data fetching via yfinance."""

import pandas as pd
import yfinance as yf


def fetch_btc_ohlcv(
    start: str = "2020-01-01",
    end: str | None = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch BTC-USD OHLCV data via yfinance.

    Returns DataFrame with columns: open, high, low, close, volume
    indexed by datetime.
    """
    ticker = yf.Ticker("BTC-USD")
    df = ticker.history(start=start, end=end, interval=interval)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.columns = ["open", "high", "low", "close", "volume"]
    df.index.name = "datetime"
    df.index = df.index.tz_localize(None)
    return df
