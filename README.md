# IDX Multi-Factor Screener & Swing Backtesting Engine

A modular Python **Quantitative Research & Backtesting Engine** for Indonesia Stock Exchange (IDX / LQ45) equities. Built directly on top of the serverless Neon PostgreSQL database populated by [idx-lq45-quant-etl](https://github.com/doranthes/idx-lq45-quant-etl) (Project #1).

## System Architecture

```text
Neon Serverless PostgreSQL (Read-Only from Project #1)
├── fact_daily_ohlcv   (3-Year OHLCV + adj_close + is_imputed)
├── fact_fundamentals  (Point-in-time valuation & quality snapshots)
└── dim_tickers & map_ticker_universe (LQ45, ^JKSE, Watchlist)
                         │
                         ▼
          [src/data_loader.py] (SQLAlchemy + Defensive Guards)
                         │
          ┌──────────────┴──────────────┐
          ▼                             ▼
[src/screener.py]              [src/backtester.py]
• 4-Factor Cross-Sectional     • Vectorized Swing Signals (MA-20 + Vol)
  Percentile Rank (0–100):     • Strict T -> T+1 Open Execution Lag
  Value, Quality, Momentum,    • IDX Transaction Fees (Buy 0.15%, Sell 0.25%)
  Low Volatility               • Conservative Exit Priority (SL -> TP -> Time-Stop)
          │                             │
          └──────────────┬──────────────┘
                         ▼
   [src/metrics.py & src/visualizer.py]
   • CAGR, Sharpe Ratio (Rf=6%), Max Drawdown, Alpha/Beta vs ^JKSE
   • Equity Curve & Underwater Drawdown PNG Charts
```

## Key Quant Engineering Safeguards

* **Strict Anti-Look-Ahead Bias:** Separates the Live Multi-Factor Screener (current fundamental snapshots) from the 3-Year Backtesting Engine (strictly price/volume signals computed at close $T$, executed at open $T+1$).
* **Realistic IDX Market Friction:** Deducts standard Indonesian retail brokerage fees (**0.15% buy**, **0.25% sell** including final income tax) on every trade and prioritizes Stop-Loss over Take-Profit if both levels are touched intraday.
* **Defensive Data Guards:** Filters out imputed suspension rows (`is_imputed = FALSE`) and neutralizes USD/IDR reporting anomalies (`P/BV > 100` or `P/E <= 0`).
* **Automated QA Gate (`pytest`):** 3/3 unit tests verifying $T \rightarrow T+1$ execution lag, conservative SL priority, fee accuracy, and bear-market regime filtering.

## Case Study: Baseline v1 vs. Swing v2 (3-Year LQ45 Backtest)

Testing the naive MA-20 + Volume Surge hypothesis against a severe IHSG bear market (`^JKSE` -23.72%, Max DD -46.31%) demonstrated why trend alignment (`Close > MA-50`) and market regime filters (`^JKSE > MA-50`) are critical:

| Metric | IHSG (`^JKSE`) | Baseline v1 (No Trend Filter) | Swing v2 (MA-50 + IHSG Regime Filter) |
| :--- | :---: | :---: | :---: |
| **Total Return** | -23.72% | -77.67% | **-18.75%** |
| **CAGR** | -9.10% | -41.13% | **-7.06%** |
| **Max Drawdown** | -46.31% | -78.41% | **-26.78%** |
| **Annualized Volatility** | — | 17.30% | **12.07%** |
| **Sharpe Ratio (Rf=6%)** | — | -2.72 | **-1.08** |
| **Beta vs ^JKSE** | 1.00 | 0.42 | **0.14** |
| **Total Trades / Win Rate** | Buy & Hold | 589 / 32.43% | **194 / 36.60%** |
| **Profit Factor** | — | 0.56 | **0.83** |

## Quickstart

```bash
# 1. Clone & set up virtual environment
git clone https://github.com/doranthes/idx-quant-backtester.git
cd idx-quant-backtester
python -m venv .venv
.venv\Scripts\activate      # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure Neon PostgreSQL connection
copy .env.example .env      # Fill in your read-only DATABASE_URL

# 4. Run QA unit tests
python -m pytest -v

# 5. Run Screener, Backtester, or both
python -m src.main --mode screen
python -m src.main --mode backtest
python -m src.main --mode all
```