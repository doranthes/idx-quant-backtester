\# IDX Multi-Factor Screener \& Swing Backtesting Engine



A modular Python \*\*Quantitative Research \& Backtesting Engine\*\* for Indonesia Stock Exchange (IDX / LQ45) equities. Built directly on top of the serverless Neon PostgreSQL database populated by \[idx-lq45-quant-etl](https://github.com/doranthes/idx-lq45-quant-etl) (Project #1).



\## System Architecture



```text

Neon Serverless PostgreSQL (Read-Only from Project #1)

├── fact\_daily\_ohlcv   (3-Year OHLCV + adj\_close + is\_imputed)

├── fact\_fundamentals  (Point-in-time valuation \& quality snapshots)

└── dim\_tickers \& map\_ticker\_universe (LQ45, ^JKSE, Watchlist)

&#x20;                        │

&#x20;                        ▼

&#x20;         \[src/data\_loader.py] (SQLAlchemy + Defensive Guards)

&#x20;                        │

&#x20;         ┌──────────────┴──────────────┐

&#x20;         ▼                             ▼

\[src/screener.py]              \[src/backtester.py]

• 4-Factor Cross-Sectional     • Vectorized Swing Signals (MA-20 + Vol)

&#x20; Percentile Rank (0–100):     • Strict T -> T+1 Open Execution Lag

&#x20; Value, Quality, Momentum,    • IDX Transaction Fees (Buy 0.15%, Sell 0.25%)

&#x20; Low Volatility               • Conservative Exit Priority (SL -> TP -> Time-Stop)

&#x20;         │                             │

&#x20;         └──────────────┬──────────────┘

&#x20;                        ▼

&#x20;  \[src/metrics.py \& src/visualizer.py]

&#x20;  • CAGR, Sharpe Ratio (Rf=6%), Max Drawdown, Alpha/Beta vs ^JKSE

&#x20;  • Equity Curve \& Underwater Drawdown PNG Charts

