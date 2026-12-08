# src/metrics.py
from typing import Dict

import numpy as np
import pandas as pd


def compute_drawdown_series(equity_series: pd.Series) -> pd.Series:
    """Menghitung seri drawdown (%) dari titik puncak (running peak) tertinggi."""
    running_max = equity_series.cummax()
    return (equity_series / running_max) - 1.0


def compute_performance_metrics(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    benchmark_series: pd.Series,
    risk_free_rate: float = 0.06,
) -> Dict[str, float]:
    """
    Menghitung metrik kinerja strategi (CAGR, Volatilitas, Sharpe, Max DD,
    Win Rate, Profit Factor, Alpha/Beta) dibandingkan dengan benchmark ^JKSE.
    """
    eq = equity_df["total_equity"].dropna()
    daily_ret = equity_df["daily_return"].dropna()

    n_days = len(eq)
    years = max(n_days / 252.0, 1e-6)

    # 1. Return & CAGR Strategi
    total_return = (eq.iloc[-1] / eq.iloc[0]) - 1.0
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0

    # 2. Risiko & Risk-Adjusted Return
    ann_vol = daily_ret.std() * np.sqrt(252)
    sharpe = (cagr - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0

    dd_series = compute_drawdown_series(eq)
    max_drawdown = float(dd_series.min())
    calmar = cagr / abs(max_drawdown) if max_drawdown < 0 else 0.0

    # 3. Statistik Transaksi (Trade-Level)
    total_trades = len(trades_df)
    if total_trades > 0:
        wins = trades_df[trades_df["net_pnl"] > 0]
        losses = trades_df[trades_df["net_pnl"] <= 0]
        win_rate = len(wins) / total_trades
        gross_profit = wins["net_pnl"].sum()
        gross_loss = abs(losses["net_pnl"].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
        avg_hold_days = float(trades_df["days_held"].mean())
        avg_trade_ret = float(trades_df["net_return_pct"].mean())
    else:
        win_rate = 0.0
        profit_factor = 0.0
        avg_hold_days = 0.0
        avg_trade_ret = 0.0

    # 4. Perbandingan terhadap Benchmark (^JKSE)
    bench_aligned = benchmark_series.reindex(eq.index).ffill().dropna()
    if len(bench_aligned) > 1:
        bench_total_ret = (bench_aligned.iloc[-1] / bench_aligned.iloc[0]) - 1.0
        bench_cagr = (bench_aligned.iloc[-1] / bench_aligned.iloc[0]) ** (1.0 / years) - 1.0
        bench_daily_ret = bench_aligned.pct_change().fillna(0.0)
        bench_dd = float(compute_drawdown_series(bench_aligned).min())

        # Hitung Beta & Annualized Alpha (CAPM)
        common_idx = daily_ret.index.intersection(bench_daily_ret.index)
        s_ret = daily_ret.loc[common_idx]
        b_ret = bench_daily_ret.loc[common_idx]
        cov_matrix = np.cov(s_ret, b_ret)
        beta = cov_matrix[0, 1] / cov_matrix[1, 1] if cov_matrix[1, 1] > 0 else 0.0
        alpha = cagr - (risk_free_rate + beta * (bench_cagr - risk_free_rate))
    else:
        bench_total_ret = 0.0
        bench_cagr = 0.0
        bench_dd = 0.0
        beta = 0.0
        alpha = 0.0

    return {
        "total_return_pct": round(total_return * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "ann_volatility_pct": round(ann_vol * 100, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": round(max_drawdown * 100, 2),
        "calmar_ratio": round(calmar, 2),
        "total_trades": int(total_trades),
        "win_rate_pct": round(win_rate * 100, 2),
        "profit_factor": round(profit_factor, 2),
        "avg_hold_days": round(avg_hold_days, 1),
        "avg_trade_return_pct": round(avg_trade_ret, 2),
        "benchmark_total_return_pct": round(bench_total_ret * 100, 2),
        "benchmark_cagr_pct": round(bench_cagr * 100, 2),
        "benchmark_max_drawdown_pct": round(bench_dd * 100, 2),
        "beta": round(beta, 2),
        "alpha_pct": round(alpha * 100, 2),
    }


def format_metrics_summary(metrics: Dict[str, float]) -> str:
    """Menyusun ringkasan rapor kinerja yang rapi untuk terminal."""
    lines = [
        "=" * 58,
        "          BACKTEST PERFORMANCE REPORT vs ^JKSE",
        "=" * 58,
        f"Strategy Total Return : {metrics['total_return_pct']:>8.2f}%  | IHSG: {metrics['benchmark_total_return_pct']:>7.2f}%",
        f"Strategy CAGR         : {metrics['cagr_pct']:>8.2f}%  | IHSG: {metrics['benchmark_cagr_pct']:>7.2f}%",
        f"Max Drawdown          : {metrics['max_drawdown_pct']:>8.2f}%  | IHSG: {metrics['benchmark_max_drawdown_pct']:>7.2f}%",
        "-" * 58,
        f"Annualized Volatility : {metrics['ann_volatility_pct']:>8.2f}%",
        f"Sharpe Ratio (Rf=6%)  : {metrics['sharpe_ratio']:>8.2f}",
        f"Calmar Ratio          : {metrics['calmar_ratio']:>8.2f}",
        f"Alpha / Beta vs ^JKSE : {metrics['alpha_pct']:>7.2f}%  /  Beta {metrics['beta']:.2f}",
        "-" * 58,
        f"Total Trades          : {metrics['total_trades']:>8d}",
        f"Win Rate              : {metrics['win_rate_pct']:>8.2f}%",
        f"Profit Factor         : {metrics['profit_factor']:>8.2f}",
        f"Avg Return / Trade    : {metrics['avg_trade_return_pct']:>8.2f}%",
        f"Avg Holding Days      : {metrics['avg_hold_days']:>8.1f} hari bursa",
        "=" * 58,
    ]
    return "\n".join(lines)