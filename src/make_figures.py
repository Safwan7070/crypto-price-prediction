"""Draw the v2 charts from the saved result tables (run after src/forecast_v2.py).

Each chart answers one question and compares at most two things, so it stays readable:
  fig01  price history of each coin (one panel per coin)
  fig02  best model per coin vs the naive benchmark (out-of-sample R2)
  fig03  Bitcoin: does the best model keep an edge over naive over time?
  fig04  Bitcoin: actual close vs the best model's forecast, last 90 days
  fig05  up/down direction accuracy per coin vs 50%
  fig06  Bitcoin: next-7-day volatility, HAR forecast vs realised, last 12 months
  fig07  volatility: HAR improvement over naive, per coin

    python src/make_figures.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
DATA_FILE = os.path.join(ROOT, "data", "crypto_daily_2013_2026.csv")
COINS = ["BTC", "ETH", "LTC", "XRP", "BNB"]
NAMES = {"BTC": "Bitcoin", "ETH": "Ethereum", "LTC": "Litecoin", "XRP": "XRP", "BNB": "Binance Coin"}
TEST_START = pd.Timestamp("2023-01-01")

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN, RED = "#2a78d6", "#eb6834", "#1baf7a", "#d64545"
COIN_COLOR = {"BTC": "#2a78d6", "ETH": "#eb6834", "LTC": "#1baf7a", "XRP": "#eda100", "BNB": "#e87ba4"}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "font.size": 12, "axes.labelsize": 12, "legend.frameon": False, "legend.fontsize": 12,
    "lines.linewidth": 2.0, "figure.dpi": 110,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=170, bbox_inches="tight")
    plt.close(fig)


def titled(ax, title, sub):
    ax.set_title(title, pad=30)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=11, color=INK2, va="bottom")


def bar_labels(ax, bars, fmt, pad):
    for b in bars:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + (pad if v >= 0 else -pad), fmt.format(v),
                ha="center", va="bottom" if v >= 0 else "top", fontsize=12, color=INK)


def main():
    os.makedirs(FIG, exist_ok=True)
    for f in os.listdir(FIG):
        if f.endswith(".png"):
            os.remove(os.path.join(FIG, f))
    m = pd.read_csv(os.path.join(TAB, "01_return_and_price_metrics.csv"))
    d = pd.read_csv(os.path.join(TAB, "02_direction_classifier.csv")).set_index("Symbol").loc[COINS]
    v = pd.read_csv(os.path.join(TAB, "03_volatility_metrics.csv"))
    raw = pd.read_csv(DATA_FILE, parse_dates=["Date"])

    # ---- fig01: price history, one panel per coin
    fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
    for ax, s in zip(axes, COINS):
        c = raw[raw.Symbol == s].set_index("Date")["Close"]
        ax.plot(c.index, c, color=COIN_COLOR[s], lw=1.6)
        ax.axvspan(TEST_START, c.index.max(), color=GRID, alpha=0.6, lw=0)
        ax.set_yscale("log")
        ax.set_title(f"{NAMES[s]} ({s})", fontsize=13)
        ax.set_ylabel("USD, log scale")
    axes[0].text(TEST_START, axes[0].get_ylim()[0] * 1.3, "  test period (2023–2026)", fontsize=11, color=INK2)
    fig.suptitle("Daily closing price, 2013–2026", x=0.02, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig01_prices_2013_2026.png")

    # ---- fig02: best model per coin, R2 vs naive
    fitted = m[m["Model"] != "Naive (tomorrow = today)"]
    best = fitted.loc[fitted.groupby("Symbol")["R2_oos vs naive %"].idxmax()].set_index("Symbol").loc[COINS]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    cols = [GREEN if x > 0 else RED for x in best["R2_oos vs naive %"]]
    bars = ax.bar(COINS, best["R2_oos vs naive %"], color=cols, width=0.55)
    bar_labels(ax, bars, "{:+.2f}%", 0.05)
    ax.set_xticks(range(len(COINS)))
    ax.set_xticklabels([f"{c}\n{mo}\np = {p:.2f}" for c, mo, p in zip(COINS, best["Model"], best["DM p-value vs naive"])])
    ax.axhline(0, color=INK, lw=1.2)
    ax.set_ylim(-0.8, 1.6)
    ax.set_ylabel("Error reduction vs naive (%)")
    ax.grid(axis="x", visible=False)
    titled(ax, "Next-day price: even the best model barely differs from 'tomorrow = today'", "Best model per coin, out-of-sample R2 on returns. 0 = same as naive. None is significant (all p > 0.05).")
    save(fig, "fig02_best_model_vs_naive.png")

    # ---- fig03 / fig04: Bitcoin with its best model
    btc_best = best.loc["BTC", "Model"]
    P = pd.read_csv(os.path.join(TAB, "predictions_BTC.csv"), index_col=0, parse_dates=True)
    edge = (P["actual_ret"] ** 2 - (P["actual_ret"] - P[btc_best]) ** 2).cumsum() * 1e4
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(edge.index, edge, color=BLUE)
    ax.axhline(0, color=INK, lw=1.2)
    ax.fill_between(edge.index, 0, edge, where=edge > 0, color=GREEN, alpha=0.15, lw=0)
    ax.fill_between(edge.index, 0, edge, where=edge < 0, color=RED, alpha=0.15, lw=0)
    ax.set_ylabel("Cumulative advantage (x 1e-4)")
    titled(ax, f"Bitcoin: {btc_best} vs naive over the test period", f"Up = model beats naive. The gain comes from a few big-move days and can vanish in one day; overall p = {best.loc['BTC', 'DM p-value vs naive']:.2f} (not significant).")
    save(fig, "fig03_btc_best_model_edge.png")

    tail = P.iloc[-90:]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(tail.index, tail["actual_close"], color=INK, lw=2.4, label="Actual close")
    ax.plot(tail.index, tail["prev_close"] * np.exp(tail[btc_best]), color=ORANGE, lw=1.8,
            label=f"{btc_best} forecast (made the day before)")
    ax.set_ylabel("USD")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    titled(ax, "Bitcoin, last 90 days: next-day close vs forecast", "The forecast follows the price one day late, which is what a random walk looks like.")
    ax.legend(loc="lower left")
    save(fig, "fig04_btc_last90_days.png")

    # ---- fig05: direction accuracy
    fig, ax = plt.subplots(figsize=(10, 5))
    acc = d["LightGBM classifier accuracy %"]
    ci = 1.96 * np.sqrt(0.25 / d["Test days"]) * 100
    ax.axhspan(50 - ci.mean(), 50 + ci.mean(), color=GRID, alpha=0.8, lw=0, label="Range a coin flip would also give (95%)")
    ax.scatter(COINS, acc, s=220, color=[COIN_COLOR[s] for s in COINS], zorder=3)
    for x, a in enumerate(acc):
        ax.text(x, a + 0.45, f"{a:.1f}%", ha="center", va="bottom", fontsize=12)
    ax.axhline(50, color=INK, lw=1.2)
    ax.set_ylim(45, 56)
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="x", visible=False)
    titled(ax, "Up/down direction accuracy (LightGBM classifier)", "All five coins sit inside the coin-flip range.")
    ax.legend(loc="upper left")
    save(fig, "fig05_direction_accuracy.png")

    # ---- fig06: BTC volatility, HAR vs realised, last 12 months
    V = pd.read_csv(os.path.join(TAB, "volatility_predictions_BTC.csv"), index_col=0, parse_dates=True)
    V = V[V.index >= V.index.max() - pd.Timedelta(days=365)]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(V.index, V["actual"] * 100, color=INK, lw=2.0, label="Realised volatility, next 7 days")
    ax.plot(V.index, V["HAR regression"] * 100, color=BLUE, lw=2.0, label="HAR forecast")
    ax.set_ylabel("Daily volatility (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    titled(ax, "Bitcoin, last 12 months: volatility forecast vs what happened", "The forecast tracks calm and stormy periods, though it cannot foresee sudden shocks.")
    ax.legend(loc="upper center", ncol=2)
    save(fig, "fig06_btc_volatility_last12m.png")

    # ---- fig07: volatility improvement per coin (HAR)
    h = v[v["Model"] == "HAR regression"].set_index("Symbol").loc[COINS]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(COINS, h["R2_oos vs naive %"], color=GREEN, width=0.55)
    bar_labels(ax, bars, "+{:.1f}%", 0.6)
    ax.set_ylim(0, 45)
    ax.set_ylabel("Error reduction vs naive (%)")
    ax.grid(axis="x", visible=False)
    titled(ax, "Volatility IS predictable: HAR beats 'next week = last week'", "R2 on log-volatility vs naive, test period 2023–2026. All p < 0.001.")
    save(fig, "fig07_volatility_improvement.png")
    print("figures saved to", FIG)


if __name__ == "__main__":
    main()
