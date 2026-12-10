# Crypto Price Prediction — BTC, ETH, LTC, XRP, BNB

Next-day price forecasting for five cryptocurrencies with **Regression, ARIMA, LightGBM and LSTM**, evaluated walk-forward against a naive "tomorrow = today" benchmark, plus **next-7-day volatility forecasting**.

Started as the final project of **CCDS 436 – Blockchain & Data Analytics** (University of Jeddah, Fall 2026, Group 2). Version 2 extends the data to December 2026 and makes the evaluation stricter.

## Key findings

| Question | Answer (test period Jan 2023 – Dec 2026, 1,438 days per coin) |
| --- | --- |
| Can the next-day **price** be predicted better than "tomorrow = today"? | **No, not reliably.** The best models reach the naive error (BTC MAPE 1.70% vs 1.70%), and no model beats naive with statistical significance on any coin (every model that does better than naive has a Diebold–Mariano p-value above 0.15). |
| Can the next-day **direction** (up/down) be predicted? | **No better than a coin flip.** LightGBM classifier accuracy is 49.5–52.0% (AUC 0.50–0.53); none is significant at 5%. |
| Can **volatility** be predicted? | **Yes.** A HAR regression cuts the error of next-7-day volatility by **31–36%** (R² on log-volatility vs naive) on all five coins, p < 0.001. |

Daily crypto prices behave close to a random walk, so a low MAPE on its own shows little skill. The useful predictable quantity is volatility, which matters for risk management (position sizing, value-at-risk).

![Best model vs naive](results/figures/fig02_best_model_vs_naive.png)

![Volatility improvement](results/figures/fig07_volatility_improvement.png)

## What changed from v1 (course submission) to v2

| | v1 — course submission | v2 — this repository |
| --- | --- | --- |
| Data | Kaggle, Apr 2013 – Jul 2021 (12,477 rows) | Kaggle + Binance, Apr 2013 – Dec 2026 (**22,387 rows**) |
| Evaluation | one chronological 80/20 split | **walk-forward**: refit every 30 days (LSTM every 180 days), test Jan 2023 – Dec 2026 |
| Target | price level (regression, RF) and returns (ARIMA, LSTM) | **log return for every model**; price = today's close × exp(predicted return) |
| Features | 7 price lags + moving averages | return lags, rolling volatility, high–low range, volume change, trend gaps, RSI, market-wide return, weekday |
| Models | Linear Regression, Random Forest, ARIMA, LSTM | Naive, Drift, ARIMA, Ridge, LightGBM, LSTM, **Ensemble** |
| Scoring | RMSE, MAE, MAPE, R², direction accuracy | + out-of-sample R² vs naive, **Diebold–Mariano test**, **binomial test** on direction, AUC |
| Extra task | — | **next-7-day volatility forecasting** (naive vs HAR vs LightGBM) |

v1 and v2 MAPE values are **not** directly comparable, because they cover different test periods. v1 results are kept unchanged in [`v1_course_submission/`](v1_course_submission/).

## Results

### Next-day price (walk-forward, Jan 2023 – Dec 2026)

MAPE on the predicted closing price. R²_oos is measured on returns against the naive benchmark; above 0 means better than naive.

| Coin | Naive MAPE | Best model (highest R²_oos) | Its MAPE | R²_oos vs naive | DM p-value |
| --- | --- | --- | --- | --- | --- |
| BTC | 1.70% | LSTM | 1.70% | +0.69% | 0.59 |
| ETH | 2.25% | ARIMA | 2.26% | −0.25% | 0.57 |
| LTC | 2.50% | ARIMA | 2.50% | +0.06% | 0.88 |
| XRP | 2.50% | Ensemble | 2.52% | +1.12% | 0.16 |
| BNB | 1.84% | Drift | 1.84% | −0.13% | 0.65 |

LightGBM on returns was **significantly worse** than naive on BTC, ETH, LTC and BNB: with this much noise, a flexible model learns noise. Full table: [`results/tables/01_return_and_price_metrics.csv`](results/tables/01_return_and_price_metrics.csv).

### Up/down direction (LightGBM classifier)

| Coin | Accuracy | Share of up days | AUC | p-value (> 50%) |
| --- | --- | --- | --- | --- |
| BTC | 49.5% | 50.3% | 0.50 | 0.65 |
| ETH | 50.6% | 50.6% | 0.50 | 0.33 |
| LTC | 50.5% | 50.6% | 0.51 | 0.37 |
| XRP | 52.0% | 48.5% | 0.53 | 0.07 |
| BNB | 51.5% | 52.2% | 0.52 | 0.13 |

### Next-7-day volatility

| Coin | Naive MAE | HAR MAE | HAR R²_oos vs naive | LightGBM R²_oos vs naive |
| --- | --- | --- | --- | --- |
| BTC | 1.01 pp | 0.81 pp | **+36.3%** | +28.4% |
| ETH | 1.38 pp | 1.10 pp | **+33.6%** | +31.5% |
| LTC | 1.50 pp | 1.18 pp | **+35.9%** | +25.9% |
| XRP | 1.83 pp | 1.43 pp | **+33.6%** | +30.0% |
| BNB | 1.08 pp | 0.93 pp | **+31.4%** | +27.1% |

pp = percentage points of daily volatility. The naive forecast is "next week's volatility = last week's". All DM p-values < 0.001.

![BTC volatility, last 12 months](results/figures/fig06_btc_volatility_last12m.png)

![BTC last 90 days](results/figures/fig04_btc_last90_days.png)

## Data

| File | Content |
| --- | --- |
| `data/kaggle_crypto_2013_2021.csv` | Original course data: [Kaggle "Cryptocurrency Historical Prices"](https://www.kaggle.com/datasets/sudalairajkumar/cryptocurrencypricehistory) (CoinMarketCap, USD) |
| `data/binance_daily_2017_2026.csv` | Binance spot daily candles vs USDT from the public Binance API |
| `data/crypto_daily_2013_2026.csv` | Merged dataset used by v2 (built by `src/build_dataset.py`) |

**Merge rule:** Kaggle up to 2021-07-06, Binance from 2021-07-07. On the 2017–2021 overlap the two sources agree closely: the daily log-return correlation is ≥ 0.988 for every coin, and the median price gap is about 0.2%. Volume after the switch is the USDT quote volume.

## Method notes (no look-ahead)

- Features use only information available at the close of day *t*; the target is the return of day *t+1*.
- At each refit date, models train only on rows whose target is already known. The volatility model drops the last 7 training rows, because their 7-day targets would reach into the future.
- Scalers are fitted on the training window only.
- ARIMA (p, 0, q) on returns: order chosen by AIC on the first training window. Coefficients are re-estimated every 30 days, then rolled forward one step at a time.
- The Ensemble is the mean of the ARIMA, Ridge, LightGBM and LSTM return forecasts.

## Repository structure

```
data/                        raw and merged datasets
src/build_dataset.py         merge Kaggle + Binance into one daily dataset
src/update_data.py           download fresh Binance candles (public API, no key) and rebuild
src/forecast_v2.py           v2 pipeline: features, walk-forward models, statistical tests
src/make_figures.py          charts from the result tables (one comparison per chart)
results/tables/              metrics and per-day predictions (CSV)
results/figures/             charts (PNG)
v1_course_submission/        original course script and its outputs, unchanged
```

## How to run

```bash
pip install -r requirements.txt
python src/update_data.py      # optional: refresh data to yesterday (needs internet)
python src/build_dataset.py
python src/forecast_v2.py      # ~8 min on a 2-core CPU, then draws the charts; FAST=1 for a quick smoke test
python src/make_figures.py     # redraw the charts only
```

## Limitations

- Daily data only. Intraday data, order-book data or on-chain metrics might contain signal that daily OHLCV does not.
- No transaction costs or trading backtest; nothing here is investment advice.
- Binance USDT prices are used as a proxy for USD after July 2021.

## Credits

CCDS 436 Blockchain & Data Analytics, University of Jeddah, Fall 2026, **Group 2** (5 students). Safwan Alghamdi presented the introduction, data and preprocessing parts of the course project.
Version 2 (data extension, walk-forward evaluation, new models, volatility task) by Safwan Alghamdi.
