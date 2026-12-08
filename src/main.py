# src/main.py
import argparse
import os

from src.backtester import run_swing_backtest
from src.data_loader import (
    build_price_matrices,
    get_engine,
    load_benchmark_data,
    load_latest_fundamentals,
    load_ohlcv_data,
    load_strategy_config,
)
from src.metrics import compute_performance_metrics, format_metrics_summary
from src.screener import run_multifactor_screener
from src.visualizer import plot_backtest_report


def run_cli(mode: str, config_path: str, universe_override: str = None):
    cfg = load_strategy_config(config_path)
    universe = universe_override or cfg["universe"]["target"]
    benchmark_ticker = cfg["universe"]["benchmark"]

    print(f"[INFO] Memuat data dari Neon PostgreSQL | Universe: {universe} | Benchmark: {benchmark_ticker}")
    engine = get_engine()
    ohlcv_df = load_ohlcv_data(engine, universe_name=universe)
    bench_series = load_benchmark_data(engine, benchmark_ticker=benchmark_ticker)

    if ohlcv_df.empty:
        raise ValueError(f"Tidak ada data OHLCV ditemukan untuk universe '{universe}'.")

    matrices = build_price_matrices(ohlcv_df)
    os.makedirs("reports", exist_ok=True)

    # ------------------------------------------------------------------
    # MODE 1: LIVE MULTI-FACTOR SCREENER
    # ------------------------------------------------------------------
    if mode in ("screen", "all"):
        print("\n" + "=" * 70)
        print("           LIVE MULTI-FACTOR SCREENER (SKOR 0 - 100)")
        print("=" * 70)
        fund_df = load_latest_fundamentals(engine, universe_name=universe)
        screen_df = run_multifactor_screener(matrices, fund_df, cfg)

        cols = [
            "rank", "ticker", "composite_score", "value_score", "quality_score",
            "momentum_score", "low_vol_score", "dist_ma20_pct", "vol_ratio", "swing_signal",
        ]
        print(screen_df[cols].head(15).to_string(index=False))

        active_sig = screen_df[screen_df["swing_signal"] == True][cols]
        print("\n--- Sinyal Swing Aktif Hari Ini ---")
        print(active_sig.to_string(index=False) if not active_sig.empty else "Tidak ada sinyal aktif hari ini.")

        csv_out = "reports/screener_latest.csv"
        screen_df.to_csv(csv_out, index=False)
        print(f"\n[SAVED] Hasil lengkap screener tersimpan di: {csv_out}")

    # ------------------------------------------------------------------
    # MODE 2: 3-YEAR SWING BACKTESTING ENGINE
    # ------------------------------------------------------------------
    if mode in ("backtest", "all"):
        print("\n[INFO] Menjalankan simulasi 3 tahun Swing Backtesting Engine...")
        equity_df, trades_df = run_swing_backtest(
            matrices, cfg, benchmark_series=bench_series
        )
        metrics = compute_performance_metrics(
            equity_df,
            trades_df,
            bench_series,
            risk_free_rate=cfg["backtest"]["risk_free_rate"],
        )
        print("\n" + format_metrics_summary(metrics))

        if not trades_df.empty:
            trades_out = "reports/trades_log.csv"
            trades_df.to_csv(trades_out, index=False)
            print(f"[SAVED] Log transaksi ({len(trades_df)} trades) tersimpan di: {trades_out}")

        chart_out = plot_backtest_report(
            equity_df,
            bench_series,
            metrics,
            title=f"IDX Swing Backtest ({universe.upper()}) vs IHSG ({benchmark_ticker})",
            output_path="reports/backtest_report.png",
        )
        print(f"[SAVED] Grafik Equity Curve & Drawdown tersimpan di: {chart_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="IDX Multi-Factor Screener & Swing Backtesting Engine"
    )
    parser.add_argument(
        "--mode",
        choices=["screen", "backtest", "all"],
        default="all",
        help="Pilih mode eksekusi: 'screen', 'backtest', atau 'all'",
    )
    parser.add_argument(
        "--config",
        default="config/strategy.yaml",
        help="Path ke file konfigurasi YAML",
    )
    parser.add_argument(
        "--universe",
        default=None,
        help="Override nama universe (misal: lq45, my_swing_watchlist, all)",
    )
    args = parser.parse_args()
    run_cli(mode=args.mode, config_path=args.config, universe_override=args.universe)