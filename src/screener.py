# src/screener.py
from typing import Dict

import numpy as np
import pandas as pd

from src.factors import compute_price_factors, compute_swing_indicators


def _pct_rank(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """
    Mengubah metrik mentah menjadi skor persentil 0-100 antar saham (cross-sectional).
    Jika nilai kosong (NaN), diisi skor netral 50 agar tidak menghukum secara ekstrem.
    """
    ranked = series.rank(pct=True, ascending=higher_is_better) * 100.0
    return ranked.fillna(50.0)


def run_multifactor_screener(
    matrices: Dict[str, pd.DataFrame],
    fundamentals_df: pd.DataFrame,
    config: Dict,
) -> pd.DataFrame:
    """
    Menghasilkan tabel rapor Multi-Factor (0-100) untuk seluruh saham di universe,
    digabungkan dengan status sinyal Swing MA-20 + Volume terbaru.
    """
    weights = config["screener_weights"]
    swing_cfg = config["swing_strategy"]

    # 1. Hitung faktor harga & sinyal swing terbaru
    price_factors = compute_price_factors(matrices)
    swing_ind = compute_swing_indicators(matrices, swing_cfg)

    latest_swing = pd.DataFrame({
        "ticker": matrices["close"].columns,
        "dist_ma20_pct": (swing_ind["dist_ma20"].iloc[-1].values * 100).round(2),
        "vol_ratio": swing_ind["vol_ratio"].iloc[-1].values.round(2),
        "swing_signal": swing_ind["swing_signal"].iloc[-1].values,
    })

    # 2. Gabungkan Fundamental + Harga + Sinyal Swing
    df = fundamentals_df.merge(price_factors, on="ticker", how="inner")
    df = df.merge(latest_swing, on="ticker", how="left")

    # 3. Hitung Skor Masing-Masing Faktor (Skala 0 - 100)
    # A. Value (P/E & P/BV lebih rendah lebih baik)
    pe_score = _pct_rank(df["trailing_pe"], higher_is_better=False)
    pbv_score = _pct_rank(df["price_to_book"], higher_is_better=False)
    df["value_score"] = ((pe_score + pbv_score) / 2.0).round(1)

    # B. Quality (ROE tinggi lebih baik, Debt/Equity rendah lebih baik)
    roe_score = _pct_rank(df["return_on_equity"], higher_is_better=True)
    de_score = _pct_rank(df["debt_to_equity"], higher_is_better=False)
    df["quality_score"] = ((roe_score + de_score) / 2.0).round(1)

    # C. Momentum (Gabungan Return 1M, 3M, 6M lebih tinggi lebih baik)
    m1_score = _pct_rank(df["ret_1m"], higher_is_better=True)
    m3_score = _pct_rank(df["ret_3m"], higher_is_better=True)
    m6_score = _pct_rank(df["ret_6m"], higher_is_better=True)
    df["momentum_score"] = ((m1_score + m3_score + m6_score) / 3.0).round(1)

    # D. Low Volatility (Volatilitas 60 hari lebih rendah lebih baik)
    df["low_vol_score"] = _pct_rank(df["vol_60d"], higher_is_better=False).round(1)

    # 4. Skor Gabungan (Composite Score) sesuai bobot strategy.yaml
    df["composite_score"] = (
        df["value_score"] * weights["value"]
        + df["quality_score"] * weights["quality"]
        + df["momentum_score"] * weights["momentum"]
        + df["low_vol_score"] * weights["low_volatility"]
    ).round(2)

    # 5. Urutkan dari peringkat #1 sampai #45
    df = df.sort_values(by="composite_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)

    return df