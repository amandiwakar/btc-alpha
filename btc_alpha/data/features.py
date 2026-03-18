"""Feature engineering for BTC regime detection."""

import numpy as np
import pandas as pd


def compute_features(
    ohlcv: pd.DataFrame,
    interval: str = "1d",
    include_asymmetry: bool = False,
    window_preset: str = "default",
) -> pd.DataFrame:
    """Compute HMM features from OHLCV data.

    Features:
        real_vol: Rolling std of log returns, annualized
        trend_strength: Directional efficiency ratio
        vol_ratio: volume / rolling mean volume
        downside_ratio (optional): ratio of downside vol to total vol
        signed_momentum: Log return over lookback period

    Parameters
    ----------
    interval : str
        Bar interval: "1d", "4h", "1h"
    window_preset : str
        "default" — original daily windows (14, 6, 20, 14)
        "daily_equiv" — 4h windows scaled to match daily lookback (84, 36, 120, 84)
        "fast" — 4h windows at ~1 week lookback (42, 18, 60, 42)
        Custom presets only apply when interval is "4h".

    Returns DataFrame with raw features + standardized versions (_z suffix).
    """
    # Window configurations
    WINDOW_CONFIGS = {
        "1d": {
            "default": {"vol": 14, "trend": 6, "vol_ratio": 20, "momentum": 14},
        },
        "4h": {
            "default": {"vol": 84, "trend": 36, "vol_ratio": 120, "momentum": 84},
            "daily_equiv": {"vol": 84, "trend": 36, "vol_ratio": 120, "momentum": 84},
            "fast": {"vol": 42, "trend": 18, "vol_ratio": 60, "momentum": 42},
            "v3": {"vol": 42, "trend": 60, "vol_ratio": 60, "momentum": 60},
            "v4": {"vol": 42, "trend": 60, "vol_ratio": 60, "momentum": 60},
            "v4b": {"vol": 42, "trend": 60, "vol_ratio": 60, "momentum": 60},
            "v5": {"vol": 42, "trend": 60, "vol_ratio": 60, "momentum": 120},
        },
        "1h": {
            "default": {"vol": 168, "trend": 72, "vol_ratio": 240, "momentum": 168},
        },
    }

    interval_config = WINDOW_CONFIGS.get(interval, WINDOW_CONFIGS["1d"])
    windows = interval_config.get(window_preset, interval_config["default"])

    df = ohlcv.copy()
    df.columns = [c.lower() for c in df.columns]
    log_ret = np.log(df["close"] / df["close"].shift(1))

    # Annualization factor
    ann_factors = {"1d": np.sqrt(365), "4h": np.sqrt(365 * 6), "1h": np.sqrt(365 * 24)}
    ann_factor = ann_factors.get(interval, np.sqrt(365))

    # 1. Realized volatility
    df["real_vol"] = log_ret.rolling(windows["vol"]).std() * ann_factor

    # 2. Trend strength (directional efficiency ratio)
    net_disp = (df["close"] - df["close"].shift(windows["trend"])).abs()
    path_len = df["close"].diff().abs().rolling(windows["trend"]).sum()
    df["trend_strength"] = (net_disp / path_len).clip(0, 1)

    # 3. Volume ratio
    df["vol_ratio"] = df["volume"] / df["volume"].rolling(windows["vol_ratio"]).mean()

    # 4. Downside ratio (return asymmetry)
    neg_returns = log_ret.clip(upper=0)
    downside_vol = neg_returns.rolling(windows["vol"]).std()
    total_vol = log_ret.rolling(windows["vol"]).std()
    df["downside_ratio"] = downside_vol / (total_vol + 1e-10)

    # 5. Signed momentum
    df["signed_momentum"] = np.log(df["close"] / df["close"].shift(windows["momentum"]))

    # 6. Volatility ratio — self-normalizing (v4/v4b)
    if window_preset in ("v4", "v4b"):
        df["vol_ratio_feat"] = (
            log_ret.rolling(42).std() / (log_ret.rolling(168).std() + 1e-10)
        )

    # 7. Contextual features (v4/v4b)
    if window_preset in ("v4", "v4b"):
        # Drawdown depth: price vs 90-bar rolling high (§3.2 spec)
        # 90 bars at 4H = 15 calendar days — captures position relative to recent peak
        rolling_high_90 = df["close"].rolling(90).max()
        df["drawdown_depth"] = (df["close"] - rolling_high_90) / rolling_high_90

        # Regime duration: count of consecutive bars where signed_momentum < 0
        # Proxy for "how long has the market been defensive"
        neg_mom = (df["signed_momentum"] < 0).astype(int)
        # Build consecutive count: reset on positive momentum
        regime_dur = []
        count = 0
        for v in neg_mom.values:
            if v == 1:
                count += 1
            else:
                count = 0
            regime_dur.append(count)
        df["regime_duration"] = regime_dur
        # Normalize to [0, 1] range with saturation at 200 bars (~33 days at 4H)
        df["regime_duration"] = (df["regime_duration"] / 200.0).clip(0, 1)

        # 60-day cumulative return: 360 bars at 4H (§3.2 spec)
        df["cum_return_60d"] = np.log(df["close"] / df["close"].shift(360))

    # Log returns
    df["log_return"] = log_ret

    # Store window config for reference
    df.attrs["window_config"] = windows
    df.attrs["interval"] = interval
    df.attrs["window_preset"] = window_preset

    # Drop NaN rows
    required = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
    if window_preset == "v4":
        required += ["vol_ratio_feat", "drawdown_depth", "regime_duration", "cum_return_60d"]
    elif window_preset == "v4b":
        required += ["vol_ratio_feat", "drawdown_depth"]
    df = df.dropna(subset=required)

    # Feature columns for standardization
    if window_preset == "v4b":
        # 4 features: vol_ratio_feat replaces real_vol, drawdown_depth replaces trend_strength
        feature_cols = ["vol_ratio_feat", "drawdown_depth", "vol_ratio", "signed_momentum"]
    elif window_preset == "v4":
        feature_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum",
                        "vol_ratio_feat", "drawdown_depth", "regime_duration", "cum_return_60d"]
    elif include_asymmetry:
        feature_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
    else:
        feature_cols = ["real_vol", "trend_strength", "vol_ratio"]

    means = df[feature_cols].mean()
    stds = df[feature_cols].std()

    for col in feature_cols:
        df[f"{col}_z"] = (df[col] - means[col]) / stds[col]

    df.attrs["scaler_means"] = means.to_dict()
    df.attrs["scaler_stds"] = stds.to_dict()

    return df
