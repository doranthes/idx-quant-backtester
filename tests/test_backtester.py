# tests/test_backtester.py
import numpy as np
import pandas as pd
import pytest

from src.backtester import run_swing_backtest


def _make_base_config(require_ihsg: bool = False) -> dict:
    return {
        "backtest": {
            "initial_capital": 100_000_000,
            "max_positions": 5,
            "buy_fee_pct": 0.0015,
            "sell_fee_pct": 0.0025,
            "risk_free_rate": 0.06,
        },
        "swing_strategy": {
            "ma_window": 3,
            "min_dist_ma_pct": -0.02,
            "max_dist_ma_pct": 0.05,
            "vol_window": 3,
            "min_vol_ratio": 1.2,
            "require_green_candle": True,
            "require_above_ma50": False,
            "require_ihsg_uptrend": require_ihsg,
            "take_profit_pct": 0.10,
            "stop_loss_pct": 0.05,
            "max_holding_days": 2,
        },
    }


def _build_matrices(dates, open_v, high_v, low_v, close_v, vol_v, ticker="TEST.JK"):
    return {
        "open": pd.DataFrame({ticker: open_v}, index=dates),
        "high": pd.DataFrame({ticker: high_v}, index=dates),
        "low": pd.DataFrame({ticker: low_v}, index=dates),
        "close": pd.DataFrame({ticker: close_v}, index=dates),
        "adj_close": pd.DataFrame({ticker: close_v}, index=dates),
        "volume": pd.DataFrame({ticker: vol_v}, index=dates),
    }


def test_no_look_ahead_execution_lag():
    """Sinyal pada penutupan hari T (index 3) wajib dieksekusi di Open hari T+1 (index 4)."""
    dates = pd.date_range("2026-01-01", periods=6, freq="B")
    matrices = _build_matrices(
        dates=dates,
        open_v=[1000, 1000, 1000, 1000, 1030, 1035],
        high_v=[1005, 1005, 1005, 1025, 1040, 1045],
        low_v=[995, 995, 995, 998, 1020, 1025],
        close_v=[1000, 1000, 1000, 1020, 1035, 1040],
        vol_v=[1000, 1000, 1000, 3000, 1000, 1000],
    )

    _, trades_df = run_swing_backtest(matrices, _make_base_config())

    assert len(trades_df) == 1
    assert trades_df.iloc[0]["entry_date"] == dates[4]
    assert trades_df.iloc[0]["entry_price"] == 1030.0
    assert trades_df.iloc[0]["exit_reason"] == "TIME_STOP"


def test_stop_loss_priority_and_idx_fees():
    """Jika Low menyentuh SL dan High menyentuh TP di hari sama, SL diprioritaskan + fee BEI terpotong."""
    dates = pd.date_range("2026-01-01", periods=5, freq="B")
    # Hari index 3 memicu sinyal; Hari index 4 open=1000, low=940 (kena SL 950), high=1120 (kena TP 1100)
    matrices = _build_matrices(
        dates=dates,
        open_v=[1000, 1000, 1000, 1000, 1000],
        high_v=[1005, 1005, 1005, 1025, 1120],
        low_v=[995, 995, 995, 998, 940],
        close_v=[1000, 1000, 1000, 1020, 1050],
        vol_v=[1000, 1000, 1000, 3000, 1000],
    )

    _, trades_df = run_swing_backtest(matrices, _make_base_config())

    assert len(trades_df) == 1
    assert trades_df.iloc[0]["exit_reason"] == "STOP_LOSS"
    assert trades_df.iloc[0]["exit_price"] == 950.0
    # Return bersih: (0.95 * (1 - 0.0025) / (1 + 0.0015)) - 1 = -5.38%
    assert trades_df.iloc[0]["net_return_pct"] == pytest.approx(-5.38, abs=0.02)


def test_ihsg_regime_filter_blocks_bear_market_entries():
    """Saat filter IHSG aktif dan ^JKSE sedang downtrend (< MA-50), tidak boleh ada entry baru."""
    dates = pd.date_range("2026-01-01", periods=60, freq="B")
    # Buat IHSG turun terus sehingga selalu di bawah MA-50 setelah hari ke-50
    bear_ihsg = pd.Series(np.linspace(7500, 5500, 60), index=dates, name="^JKSE")

    open_v = [1000.0] * 60
    close_v = [1000.0] * 60
    vol_v = [1000.0] * 60
    # Paksa muncul sinyal kuat di hari ke-55
    close_v[55] = 1020.0
    vol_v[55] = 5000.0

    matrices = _build_matrices(
        dates=dates,
        open_v=open_v,
        high_v=[c + 5 for c in close_v],
        low_v=[c - 5 for c in close_v],
        close_v=close_v,
        vol_v=vol_v,
    )

    eq_df, trades_df = run_swing_backtest(
        matrices, _make_base_config(require_ihsg=True), benchmark_series=bear_ihsg
    )

    assert len(trades_df) == 0
    assert eq_df["total_equity"].iloc[-1] == 100_000_000.0