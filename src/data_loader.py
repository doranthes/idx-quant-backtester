# src/data_loader.py
import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

load_dotenv()


def load_strategy_config(path: str = "config/strategy.yaml") -> Dict:
    """Membaca file konfigurasi strategi YAML."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_engine() -> Engine:
    """Membuat koneksi read-only ke Neon PostgreSQL via SQLAlchemy."""
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise ValueError("DATABASE_URL tidak ditemukan di file .env")

    # Normalisasi awalan URL agar kompatibel dengan driver psycopg v3
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg://", 1)

    return create_engine(db_url, pool_pre_ping=True)


def load_ohlcv_data(
    engine: Engine,
    universe_name: str = "lq45",
    exclude_imputed: bool = True,
) -> pd.DataFrame:
    """
    Menarik histori OHLCV dari fact_daily_ohlcv berdasarkan universe.
    Jika universe_name='all', tarik seluruh emiten non-benchmark yang aktif.
    """
    imputed_filter = "AND o.is_imputed = FALSE" if exclude_imputed else ""

    if universe_name == "all":
        query = text(f"""
            SELECT o.ticker, o.trade_date, o.open, o.high, o.low,
                   o.close, o.adj_close, o.volume, o.is_imputed, o.has_anomaly
            FROM fact_daily_ohlcv o
            JOIN dim_tickers t ON o.ticker = t.ticker
            WHERE t.is_benchmark = FALSE
              {imputed_filter}
            ORDER BY o.trade_date ASC, o.ticker ASC
        """)
        params = {}
    else:
        query = text(f"""
            SELECT o.ticker, o.trade_date, o.open, o.high, o.low,
                   o.close, o.adj_close, o.volume, o.is_imputed, o.has_anomaly
            FROM fact_daily_ohlcv o
            JOIN map_ticker_universe m ON o.ticker = m.ticker
            JOIN dim_universes u ON m.universe_id = u.universe_id
            WHERE u.universe_name = :universe_name
              AND m.is_active = TRUE
              {imputed_filter}
            ORDER BY o.trade_date ASC, o.ticker ASC
        """)
        params = {"universe_name": universe_name}

    df = pd.read_sql(query, engine, params=params)
    if df.empty:
        return df

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    num_cols = ["open", "high", "low", "close", "adj_close", "volume"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def load_benchmark_data(
    engine: Engine, benchmark_ticker: str = "^JKSE"
) -> pd.Series:
    """Menarik seri harga penutupan (adj_close) IHSG sebagai benchmark."""
    query = text("""
        SELECT trade_date, adj_close
        FROM fact_daily_ohlcv
        WHERE ticker = :ticker
        ORDER BY trade_date ASC
    """)
    df = pd.read_sql(query, engine, params={"ticker": benchmark_ticker})
    if df.empty:
        return pd.Series(dtype=float, name=benchmark_ticker)

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["adj_close"] = pd.to_numeric(df["adj_close"], errors="coerce")
    return df.set_index("trade_date")["adj_close"].rename(benchmark_ticker)


def load_latest_fundamentals(
    engine: Engine, universe_name: str = "lq45"
) -> pd.DataFrame:
    """
    Menarik snapshot fundamental terbaru per emiten dari fact_fundamentals,
    dilengkapi defensive guard (P/BV > 100 -> NaN & P/E <= 0 -> NaN).
    """
    if universe_name == "all":
        query = text("""
            SELECT DISTINCT ON (f.ticker)
                   f.ticker, t.company_name, t.sector, f.as_of_date,
                   f.market_cap, f.trailing_pe, f.price_to_book,
                   f.return_on_equity, f.debt_to_equity, f.dividend_yield
            FROM fact_fundamentals f
            JOIN dim_tickers t ON f.ticker = t.ticker
            WHERE t.is_benchmark = FALSE
            ORDER BY f.ticker, f.as_of_date DESC
        """)
        params = {}
    else:
        query = text("""
            SELECT DISTINCT ON (f.ticker)
                   f.ticker, t.company_name, t.sector, f.as_of_date,
                   f.market_cap, f.trailing_pe, f.price_to_book,
                   f.return_on_equity, f.debt_to_equity, f.dividend_yield
            FROM fact_fundamentals f
            JOIN dim_tickers t ON f.ticker = t.ticker
            JOIN map_ticker_universe m ON f.ticker = m.ticker
            JOIN dim_universes u ON m.universe_id = u.universe_id
            WHERE u.universe_name = :universe_name
              AND m.is_active = TRUE
            ORDER BY f.ticker, f.as_of_date DESC
        """)
        params = {"universe_name": universe_name}

    df = pd.read_sql(query, engine, params=params)
    if df.empty:
        return df

    num_cols = [
        "market_cap", "trailing_pe", "price_to_book",
        "return_on_equity", "debt_to_equity", "dividend_yield"
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Defensive Guard: bersihkan anomali valuasi & USD/IDR mismatch
    df.loc[df["trailing_pe"] <= 0, "trailing_pe"] = np.nan
    df.loc[(df["price_to_book"] <= 0) | (df["price_to_book"] > 100), "price_to_book"] = np.nan

    return df


def build_price_matrices(ohlcv_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Mengubah data long-format menjadi dictionary pivot matrix (index=trade_date, columns=ticker).
    Format matrix ini memungkinkan komputasi vektor (vectorized) yang jauh lebih cepat dari looping.
    """
    matrices = {}
    for col in ["open", "high", "low", "close", "adj_close", "volume"]:
        matrices[col] = ohlcv_df.pivot(index="trade_date", columns="ticker", values=col)
    return matrices