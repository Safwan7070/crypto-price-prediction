"""Build one clean daily dataset (2013 -> today) for BTC, ETH, LTC, XRP and BNB.

Sources
-------
1. data/kaggle_crypto_2013_2021.csv  - the original course dataset
   (Kaggle "Cryptocurrency Historical Prices", CoinMarketCap USD prices), ends 2021-07-06.
2. data/binance_daily_2017_2026.csv  - Binance spot daily candles against USDT,
   downloaded from the public Binance API (see src/update_data.py).

Rule: Kaggle rows are used up to and including 2021-07-06, Binance rows from 2021-07-07.
On the 2017-2021 overlap the two sources agree closely (daily log-return correlation
>= 0.988 for every coin), so the switch does not create a break in the series.
The last Binance candle is dropped if it is today's (still open) candle.

Output: data/crypto_daily_2013_2026.csv with columns
        Symbol, Date, Open, High, Low, Close, Volume, Source
"""
from __future__ import annotations

import os
from datetime import datetime, timezone

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SPLICE = pd.Timestamp("2021-07-06")
COINS = ["BTC", "ETH", "LTC", "XRP", "BNB"]


def build() -> pd.DataFrame:
    k = pd.read_csv(os.path.join(DATA, "kaggle_crypto_2013_2021.csv"))
    k["Date"] = pd.to_datetime(k["Date"]).dt.normalize()
    k = k[k["Date"] <= SPLICE].assign(Source="kaggle_coinmarketcap_usd")
    k = k[["Symbol", "Date", "Open", "High", "Low", "Close", "Volume", "Source"]]

    b = pd.read_csv(os.path.join(DATA, "binance_daily_2017_2026.csv"))
    b["Date"] = pd.to_datetime(b["Date"])
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    b = b[(b["Date"] > SPLICE) & (b["Date"] < today)].assign(Source="binance_usdt")
    # Binance volume is in coins; keep the quote (USDT) volume so both sources are in dollars
    b = b.assign(Volume=b["QuoteVolume"])[["Symbol", "Date", "Open", "High", "Low", "Close", "Volume", "Source"]]

    df = pd.concat([k, b]).sort_values(["Symbol", "Date"])
    df = df[df["Symbol"].isin(COINS)].drop_duplicates(["Symbol", "Date"], keep="last")
    df.to_csv(os.path.join(DATA, "crypto_daily_2013_2026.csv"), index=False)
    return df


if __name__ == "__main__":
    d = build()
    print(d.groupby("Symbol")["Date"].agg(["min", "max", "count"]))
