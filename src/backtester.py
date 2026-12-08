# src/backtester.py
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.factors import compute_swing_indicators


def run_swing_backtest(
    matrices: Dict[str, pd.DataFrame],
    config: Dict,
    benchmark_series: pd.Series = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Menjalankan simulasi historis Strategi Swing Harian/Mingguan (MA-20 + Volume Surge).
    Mengembalikan:
      1. equity_df : Kurva ekuitas harian (index=trade_date)
      2. trades_df : Log lengkap seluruh transaksi (entry, exit, alasan keluar, PnL bersih)
    """
    bt_cfg = config["backtest"]
    sw_cfg = config["swing_strategy"]

    initial_capital = float(bt_cfg["initial_capital"])
    max_positions = int(bt_cfg["max_positions"])
    buy_fee = float(bt_cfg["buy_fee_pct"])
    sell_fee = float(bt_cfg["sell_fee_pct"])

    tp_pct = float(sw_cfg["take_profit_pct"])
    sl_pct = float(sw_cfg["stop_loss_pct"])
    max_hold_days = int(sw_cfg["max_holding_days"])

    # Hitung indikator swing secara vectorized (bebas look-ahead bias)
    indicators = compute_swing_indicators(matrices, sw_cfg, benchmark_series=benchmark_series)
    signals = indicators["swing_signal"]
    vol_ratios = indicators["vol_ratio"]

    open_m = matrices["open"]
    high_m = matrices["high"]
    low_m = matrices["low"]
    close_m = matrices["close"]
    dates = close_m.index

    cash = initial_capital
    # Posisi aktif: {ticker: {entry_date, entry_price, shares, cost_basis, days_held}}
    positions: Dict[str, Dict] = {}
    pending_buys: List[str] = []

    equity_records = []
    trade_logs = []

    for i, current_date in enumerate(dates):
        # ------------------------------------------------------------------
        # 1. EKSEKUSI BELI (T+1 OPEN) dari sinyal penutupan kemarin
        # ------------------------------------------------------------------
        if pending_buys and len(positions) < max_positions:
            # Hitung estimasi total ekuitas saat ini untuk alokasi per slot
            est_pos_val = sum(
                pos["shares"] * open_m.loc[current_date, t]
                for t, pos in positions.items()
                if pd.notna(open_m.loc[current_date, t])
            )
            slot_budget = (cash + est_pos_val) / max_positions

            for ticker in pending_buys:
                if len(positions) >= max_positions:
                    break
                if ticker in positions:
                    continue

                entry_price = open_m.loc[current_date, ticker]
                if pd.isna(entry_price) or entry_price <= 0:
                    continue

                # Alokasikan dana sebesar slot_budget (atau sisa cash jika lebih kecil)
                alloc = min(cash, slot_budget)
                if alloc <= 0:
                    break

                # Potong fee beli BEI (0.15%)
                net_alloc = alloc / (1.0 + buy_fee)
                shares = net_alloc / entry_price
                cash -= alloc

                positions[ticker] = {
                    "entry_date": current_date,
                    "entry_price": float(entry_price),
                    "shares": float(shares),
                    "cost_basis": float(alloc),  # Total modal keluar termasuk fee beli
                    "days_held": 0,
                }

        # Reset antrean beli setelah jam pembukaan
        pending_buys = []

        # ------------------------------------------------------------------
        # 2. CEK ATURAN EXIT (SL -> TP -> MAX HOLDING DAYS)
        # ------------------------------------------------------------------
        tickers_to_close = []
        for ticker, pos in positions.items():
            pos["days_held"] += 1

            o_p = open_m.loc[current_date, ticker]
            h_p = high_m.loc[current_date, ticker]
            l_p = low_m.loc[current_date, ticker]
            c_p = close_m.loc[current_date, ticker]

            if pd.isna(c_p):
                continue

            entry_p = pos["entry_price"]
            sl_price = entry_p * (1.0 - sl_pct)
            tp_price = entry_p * (1.0 + tp_pct)

            exit_price = None
            exit_reason = None

            # A. Cek Stop-Loss dulu (konservatif)
            if pd.notna(l_p) and l_p <= sl_price:
                # Jika open langsung gap down di bawah SL, keluar di harga open
                exit_price = min(float(o_p), sl_price) if pd.notna(o_p) else sl_price
                exit_reason = "STOP_LOSS"
            # B. Cek Take-Profit
            elif pd.notna(h_p) and h_p >= tp_price:
                # Jika open langsung gap up di atas TP, keluar di harga open
                exit_price = max(float(o_p), tp_price) if pd.notna(o_p) else tp_price
                exit_reason = "TAKE_PROFIT"
            # C. Cek Batas Waktu Holding Mingguan (Time-Stop)
            elif pos["days_held"] >= max_hold_days:
                exit_price = float(c_p)
                exit_reason = "TIME_STOP"

            if exit_price is not None:
                tickers_to_close.append((ticker, exit_price, exit_reason))

        # Eksekusi penutupan posisi & catat ke log transaksi
        for ticker, exit_price, exit_reason in tickers_to_close:
            pos = positions.pop(ticker)
            gross_proceeds = pos["shares"] * exit_price
            net_proceeds = gross_proceeds * (1.0 - sell_fee)  # Potong fee jual 0.25%
            cash += net_proceeds

            net_pnl = net_proceeds - pos["cost_basis"]
            net_ret_pct = (net_pnl / pos["cost_basis"]) * 100.0

            trade_logs.append({
                "ticker": ticker,
                "entry_date": pos["entry_date"],
                "entry_price": round(pos["entry_price"], 2),
                "exit_date": current_date,
                "exit_price": round(exit_price, 2),
                "days_held": pos["days_held"],
                "exit_reason": exit_reason,
                "net_pnl": round(net_pnl, 2),
                "net_return_pct": round(net_ret_pct, 2),
            })

        # ------------------------------------------------------------------
        # 3. MARK-TO-MARKET EKUITAS HARIAN (PENUTUPAN HARI T)
        # ------------------------------------------------------------------
        positions_value = 0.0
        for ticker, pos in positions.items():
            c_p = close_m.loc[current_date, ticker]
            # Jika close hari ini NaN, gunakan entry_price sebagai fallback aman
            val_price = float(c_p) if pd.notna(c_p) else pos["entry_price"]
            positions_value += pos["shares"] * val_price

        total_equity = cash + positions_value
        equity_records.append({
            "trade_date": current_date,
            "cash": round(cash, 2),
            "positions_value": round(positions_value, 2),
            "total_equity": round(total_equity, 2),
            "active_positions": len(positions),
        })

        # ------------------------------------------------------------------
        # 4. GENERATE SINYAL PENUTUPAN HARI T (UNTUK EKSEKUSI BESOK T+1)
        # ------------------------------------------------------------------
        if i < len(dates) - 1:
            today_signals = signals.loc[current_date]
            candidates = today_signals[today_signals].index.tolist()
            # Filter agar tidak membeli saham yang sudah dipegang
            candidates = [t for t in candidates if t not in positions]

            if candidates:
                # Urutkan kandidat berdasarkan lonjakan volume tertinggi hari T
                cand_vols = vol_ratios.loc[current_date, candidates].fillna(0)
                pending_buys = cand_vols.sort_values(ascending=False).index.tolist()

    equity_df = pd.DataFrame(equity_records).set_index("trade_date")
    equity_df["daily_return"] = equity_df["total_equity"].pct_change().fillna(0.0)

    trades_df = pd.DataFrame(trade_logs)
    return equity_df, trades_df