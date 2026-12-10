"""Refresh data/binance_daily_2017_2026.csv from the public Binance API (no key needed),
then rebuild the merged dataset.

    python src/update_data.py

Needs internet access to api.binance.com. Writes daily candles (UTC) for the five coins
against USDT, from 2017 to yesterday.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "binance_daily_2017_2026.csv")
URL = "https://api.binance.com/api/v3/klines"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "LTCUSDT", "XRPUSDT", "BNBUSDT"]


def fetch(symbol: str, start_ms: int) -> list[list]:
    rows = []
    while True:
        r = requests.get(URL, params={"symbol": symbol, "interval": "1d",
                                      "startTime": start_ms, "limit": 1000}, timeout=30)
        r.raise_for_status()
        k = r.json()
        if not k:
            break
        rows += k
        start_ms = k[-1][0] + 86_400_000
        if len(k) < 1000:
            break
        time.sleep(0.2)
    return rows


def main() -> None:
    start = int(datetime(2017, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    out = []
    for s in SYMBOLS:
        for c in fetch(s, start):
            out.append({"Symbol": s.replace("USDT", ""),
                        "Date": datetime.fromtimestamp(c[0] / 1000, tz=timezone.utc).date().isoformat(),
                        "Open": c[1], "High": c[2], "Low": c[3], "Close": c[4],
                        "Volume": c[5], "QuoteVolume": c[7]})
        print(f"{s}: done")
    pd.DataFrame(out).to_csv(OUT, index=False)
    print("saved", OUT)

    from build_dataset import build
    build()


if __name__ == "__main__":
    main()
