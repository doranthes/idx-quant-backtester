# src/visualizer.py
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from src.metrics import compute_drawdown_series


def plot_backtest_report(
    equity_df: pd.DataFrame,
    benchmark_series: pd.Series,
    metrics: dict,
    title: str = "IDX Swing Strategy vs IHSG (^JKSE)",
    output_path: str = "reports/backtest_report.png",
) -> str:
    """Menyimpan grafik Equity Curve & Drawdown ke folder reports/."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    eq = equity_df["total_equity"]
    initial_cap = eq.iloc[0]

    # Normalisasi benchmark ^JKSE ke modal awal yang sama (Rp100 juta)
    bench = benchmark_series.reindex(eq.index).ffill()
    bench_norm = (bench / bench.iloc[0]) * initial_cap

    strat_dd = compute_drawdown_series(eq) * 100.0
    bench_dd = compute_drawdown_series(bench_norm) * 100.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7.5), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True
    )
    fig.patch.set_facecolor("white")

    # --- Panel 1: Equity Curve (dalam Juta Rupiah) ---
    ax1.plot(
        eq.index, eq / 1e6,
        label=f"Swing Strategy ({metrics['total_return_pct']:+.1f}% | Sharpe {metrics['sharpe_ratio']:.2f})",
        color="#1f77b4", linewidth=2.0,
    )
    ax1.plot(
        bench_norm.index, bench_norm / 1e6,
        label=f"Benchmark IHSG ^JKSE ({metrics['benchmark_total_return_pct']:+.1f}%)",
        color="#7f7f7f", linestyle="--", linewidth=1.6,
    )
    ax1.axhline(initial_cap / 1e6, color="#d62728", linestyle=":", linewidth=1.0, alpha=0.7)
    ax1.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax1.set_ylabel("Portfolio Value (Rp Juta)", fontsize=10)
    ax1.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # --- Panel 2: Drawdown (%) ---
    ax2.fill_between(strat_dd.index, strat_dd, 0, color="#d62728", alpha=0.25, label="Strategy Drawdown")
    ax2.plot(strat_dd.index, strat_dd, color="#d62728", linewidth=1.2)
    ax2.plot(bench_dd.index, bench_dd, color="#7f7f7f", linestyle="--", linewidth=1.0, label="IHSG Drawdown")
    ax2.set_ylabel("Drawdown (%)", fontsize=10)
    ax2.set_xlabel("Trade Date", fontsize=10)
    ax2.legend(loc="lower left", frameon=True, fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path