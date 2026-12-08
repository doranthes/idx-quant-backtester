# src/factors.py
from typing import Dict

import numpy as np
import pandas as pd


def compute_swing_indicators(
    matrices: Dict[str, pd.DataFrame],
    swing_cfg: Dict,
    benchmark_series: pd.Series = None,
) -> Dict[str, pd.DataFrame]:
    """
    Menghitung indikator Swing Harian/Mingguan secara vectorized (bebas look-ahead bias).
    Mendukung filter tren saham (MA-50) dan filter regime pasar IHSG (^JKSE > MA-50).
    """
    close = matrices["close"]
    open_p = matrices["open"]
    volume = matrices["volume"]

    ma_window = swing_cfg.get("ma_window", 20)
    vol_window = swing_cfg.get("vol_window", 20)
    min_dist = swing_cfg.get("min_dist_ma_pct", -0.02)
    max_dist = swing_cfg.get("max_dist_ma_pct", 0.05)
    min_vol_ratio = swing_cfg.get("min_vol_ratio", 1.2)
    require_green = swing_cfg.get("require_green_candle", True)
    require_ma50 = swing_cfg.get("require_above_ma50", False)
    require_ihsg = swing_cfg.get("require_ihsg_uptrend", False)

    # 1. Moving Average 20 & 50
    ma20 = close.rolling(window=ma_window, min_periods=ma_window).mean()
    ma50 = close.rolling(window=50, min_periods=50).mean()
    dist_ma20 = (close / ma20) - 1.0

    # 2. Rata-rata Volume & Rasio Lonjakan Volume
    avg_vol20 = volume.rolling(window=vol_window, min_periods=vol_window).mean()
    vol_ratio = volume / avg_vol20.replace(0, np.nan)

    # 3. Konfirmasi Candle Hijau (Close > Open)
    is_green = close > open_p

    # 4. Sinyal Entry Dasar
    signal = (
        (dist_ma20 >= min_dist)
        & (dist_ma20 <= max_dist)
        & (vol_ratio >= min_vol_ratio)
    )
    if require_green:
        signal = signal & is_green
    if require_ma50:
        signal = signal & (close > ma50)

    # 5. Filter Regime Pasar IHSG (^JKSE > MA-50)
    if require_ihsg and benchmark_series is not None and not benchmark_series.empty:
        bench_aligned = benchmark_series.reindex(close.index).ffill()
        bench_ma50 = bench_aligned.rolling(window=50, min_periods=50).mean()
        ihsg_healthy = (bench_aligned > bench_ma50).fillna(False)
        signal = signal.mul(ihsg_healthy, axis=0)

    return {
        "ma20": ma20,
        "ma50": ma50,
        "dist_ma20": dist_ma20,
        "avg_vol20": avg_vol20,
        "vol_ratio": vol_ratio,
        "is_green": is_green,
        "swing_signal": signal.fillna(False),
    }


def compute_price_factors(matrices: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Menghitung faktor berbasis harga terbaru per ticker untuk Live Multi-Factor Screener:
    - Return 1M (21 hari bursa), 3M (63 hari), 6M (126 hari) menggunakan adj_close
    - 60-Day Annualized Volatility (risiko fluktuasi)
    """
    adj_close = matrices["adj_close"]

    ret_1m = adj_close.pct_change(21).iloc[-1]
    ret_3m = adj_close.pct_change(63).iloc[-1]
    ret_6m = adj_close.pct_change(126).iloc[-1]

    # Volatilitas tahunan dari 60 hari bursa terakhir
    daily_ret = adj_close.pct_change()
    vol_60d = daily_ret.tail(60).std() * np.sqrt(252)

    df = pd.DataFrame({
        "ret_1m": ret_1m,
        "ret_3m": ret_3m,
        "ret_6m": ret_6m,
        "vol_60d": vol_60d,
        "last_close": matrices["close"].iloc[-1],
    })
    df.index.name = "ticker"
    return df.reset_index()