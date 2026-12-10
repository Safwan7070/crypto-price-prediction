# -*- coding: utf-8 -*-
"""
Crypto price prediction - version 2 (improved)
================================================
Version 1 (folder v1_course_submission/) was the CCDS 436 group submission:
Kaggle data to July 2021, one 80/20 split, Linear Regression / Random Forest / ARIMA / LSTM.

What version 2 changes
----------------------
1. Data      : 2013 -> Dec 2026 (Kaggle + Binance, see src/build_dataset.py), 5.4 more years,
               including the 2022 crash and the 2024-2025 rally.
2. Target    : next-day LOG RETURN for every model (price forecast = today's close x exp(return)).
               v1 showed that models fed raw price levels break when prices leave the training range.
3. Evaluation: walk-forward (expanding window). Test period 2023-01-01 -> end of data; fast models are
               refitted every 30 days and the LSTM every 180 days, always on past data only.
4. Features  : lagged returns, rolling volatility, high-low range, volume change, trend gaps,
               RSI, a market-wide return across the five coins, day of week.
5. Models    : Naive (tomorrow = today), Drift, ARIMA, Ridge, LightGBM, LSTM and an Ensemble
               (mean of ARIMA, Ridge, LightGBM and LSTM).
6. Honest scoring: besides MAPE/RMSE, every model is scored against the naive benchmark with
               out-of-sample R2 on returns, a Diebold-Mariano test, and direction accuracy with a
               binomial test against 50%.
7. New task  : next-7-day VOLATILITY forecasting (naive vs HAR regression vs LightGBM). Unlike the
               price itself, volatility is predictable, which the results show.

Run:   pip install -r requirements.txt
       python src/build_dataset.py
       python src/forecast_v2.py            (about 15-25 minutes on a laptop CPU)
"""
from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import stats
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from statsmodels.tsa.arima.model import ARIMA
import lightgbm as lgb

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- settings
SEED = 42
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(ROOT, "data", "crypto_daily_2013_2026.csv")
FIG = os.path.join(ROOT, "results", "figures")
OUT = os.path.join(ROOT, "results", "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

COINS = ["BTC", "ETH", "LTC", "XRP", "BNB"]
NAMES = {"BTC": "Bitcoin", "ETH": "Ethereum", "LTC": "Litecoin", "XRP": "XRP", "BNB": "Binance Coin"}
TEST_START = pd.Timestamp("2023-01-01")
REFIT_DAYS = 30          # Ridge / LightGBM / ARIMA / volatility models
LSTM_REFIT_DAYS = 180
LOOKBACK = 30
VOL_H = 7                # volatility horizon (days)
FAST = os.environ.get("FAST") == "1"   # quick smoke test: fewer LSTM refits and epochs

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COIN_COLOR = {"BTC": "#2a78d6", "ETH": "#eb6834", "LTC": "#1baf7a", "XRP": "#eda100", "BNB": "#e87ba4"}
MODEL_COLOR = {"Naive (tomorrow = today)": MUTED, "Drift": "#b9b8b0", "ARIMA": "#eb6834", "Ridge": "#2a78d6",
               "LightGBM": "#eda100", "LSTM": "#1baf7a", "Ensemble": "#7a5bd6"}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "font.size": 10, "legend.frameon": False, "lines.linewidth": 1.5, "figure.dpi": 110,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- data
raw = pd.read_csv(DATA_FILE, parse_dates=["Date"])
panel = {}
for s in COINS:
    d = raw[raw.Symbol == s].set_index("Date").sort_index().asfreq("D")
    d[["Open", "High", "Low", "Close", "Volume"]] = d[["Open", "High", "Low", "Close", "Volume"]].ffill()
    panel[s] = d
close = pd.DataFrame({s: panel[s]["Close"] for s in COINS})
logret = np.log(close).diff()
market_ret = logret.mean(axis=1, skipna=True)          # equal-weight market return of available coins
print("Data:", close.index.min().date(), "->", close.index.max().date())


def features(s: str) -> pd.DataFrame:
    """Everything is known at the end of day t. Targets refer to day t+1 (or t+1..t+7)."""
    d = panel[s]
    r = np.log(d["Close"]).diff()
    f = pd.DataFrame(index=d.index)
    for k in range(7):
        f[f"ret_lag{k}"] = r.shift(k)
    f["ret_mean7"] = r.rolling(7).mean()
    f["ret_mean30"] = r.rolling(30).mean()
    f["vol7"] = r.rolling(7).std()
    f["vol30"] = r.rolling(30).std()
    f["vol90"] = r.rolling(90).std()
    rng = np.log(d["High"] / d["Low"]).replace([np.inf, -np.inf], np.nan)
    f["range"] = rng
    f["range7"] = rng.rolling(7).mean()
    lv = np.log(d["Volume"].where(d["Volume"] > 0))
    f["vol_chg1"] = lv.diff()
    f["vol_z30"] = (lv - lv.rolling(30).mean()) / lv.rolling(30).std()
    for w in (7, 30, 90):
        f[f"gap_ma{w}"] = d["Close"] / d["Close"].rolling(w).mean() - 1
    up = r.clip(lower=0).rolling(14).mean()
    dn = (-r.clip(upper=0)).rolling(14).mean()
    f["rsi14"] = up / (up + dn)
    f["mkt_ret0"] = market_ret
    f["mkt_ret1"] = market_ret.shift(1)
    f["dow"] = f.index.dayofweek
    f["target_ret"] = r.shift(-1)
    # realised volatility over the next VOL_H days (annualisation not needed)
    fut = pd.concat([r.shift(-k) for k in range(1, VOL_H + 1)], axis=1)
    f["target_vol"] = np.sqrt((fut ** 2).mean(axis=1, skipna=False))
    f["rv_d"] = r.abs()
    f["rv_w"] = np.sqrt((r ** 2).rolling(7).mean())
    f["rv_m"] = np.sqrt((r ** 2).rolling(30).mean())
    f["close"] = d["Close"]
    return f


FEATS = [f"ret_lag{k}" for k in range(7)] + ["ret_mean7", "ret_mean30", "vol7", "vol30", "vol90", "range",
         "range7", "vol_chg1", "vol_z30", "gap_ma7", "gap_ma30", "gap_ma90", "rsi14", "mkt_ret0", "mkt_ret1", "dow"]
VOL_FEATS = ["rv_d", "rv_w", "rv_m", "range", "range7", "vol90", "vol_z30"]


def refit_points(dates: pd.DatetimeIndex, every: int) -> list[pd.Timestamp]:
    return list(dates[::every])


# ---------------------------------------------------------------- models
def lgb_reg():
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.02, num_leaves=15, min_child_samples=60,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                             random_state=SEED, verbose=-1, n_jobs=2)


def lgb_clf():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.02, num_leaves=15, min_child_samples=60,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                              random_state=SEED, verbose=-1, n_jobs=2)


def build_lstm(n_feat: int):
    m = Sequential([Input(shape=(LOOKBACK, n_feat)), LSTM(32), Dropout(0.2), Dense(16, activation="relu"), Dense(1)])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="huber")
    return m


LSTM_COLS = ["ret_lag0", "range", "vol_chg1", "mkt_ret0"]


def lstm_windows(X: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.stack([X[i - LOOKBACK + 1:i + 1] for i in idx])


def select_arima(train: pd.Series):
    best, best_aic = (0, 0, 0), np.inf
    for p in range(3):
        for q in range(3):
            try:
                aic = ARIMA(train.values, order=(p, 0, q), trend="c").fit().aic
            except Exception:
                continue
            if aic < best_aic:
                best, best_aic = (p, 0, q), aic
    return best


# ---------------------------------------------------------------- evaluation helpers
def dm_test(e_model: np.ndarray, e_bench: np.ndarray) -> float:
    """Diebold-Mariano (squared error, one-step, two-sided). Small p => accuracy differs."""
    d = e_model ** 2 - e_bench ** 2
    d = d[~np.isnan(d)]
    n = len(d)
    stat = d.mean() / (d.std(ddof=1) / np.sqrt(n))
    return float(2 * (1 - stats.t.cdf(abs(stat), df=n - 1)))


def price_metrics(actual, pred):
    err = actual - pred
    return {"RMSE": np.sqrt(np.mean(err ** 2)), "MAE": np.mean(np.abs(err)),
            "MAPE %": np.mean(np.abs(err / actual)) * 100}


RET_MODELS = ["Naive (tomorrow = today)", "Drift", "ARIMA", "Ridge", "LightGBM", "LSTM", "Ensemble"]
rows, dir_rows, vol_rows, preds_all, imp_all, vol_preds_all = [], [], [], {}, {}, {}
t0 = time.time()

for s in COINS:
    print(f"\n========== {NAMES[s]} ({s}) ==========")
    f = features(s).dropna(subset=FEATS + ["target_ret"])
    f = f[f.index >= f.index.min() + pd.Timedelta(days=90)]           # drop warm-up period
    test = f[f.index >= TEST_START - pd.Timedelta(days=1)]           # rows whose target day >= TEST_START
    test = test[test.index < f.index.max()]
    P = pd.DataFrame(index=test.index + pd.Timedelta(days=1))           # indexed by the predicted day
    P["actual_ret"] = test["target_ret"].values
    P["prev_close"] = test["close"].values
    P["actual_close"] = P["prev_close"] * np.exp(P["actual_ret"])
    for m in RET_MODELS:
        P[m] = np.nan
    P["P(up) LightGBM"] = np.nan

    # ---- fast models, refitted every REFIT_DAYS
    arima_order = None
    pts = refit_points(test.index, REFIT_DAYS)
    for j, start in enumerate(pts):
        end = pts[j + 1] if j + 1 < len(pts) else test.index.max() + pd.Timedelta(days=1)
        blk = test[(test.index >= start) & (test.index < end)]
        tr = f[f.index < start]                                   # target of last train row = close of `start` day: known
        X, y = tr[FEATS].values, tr["target_ret"].values
        out = P.index.isin(blk.index + pd.Timedelta(days=1))

        P.loc[out, "Naive (tomorrow = today)"] = 0.0
        P.loc[out, "Drift"] = y.mean()

        sc = StandardScaler().fit(X)
        P.loc[out, "Ridge"] = Ridge(alpha=50.0).fit(sc.transform(X), y).predict(sc.transform(blk[FEATS].values))

        g = lgb_reg().fit(X, y)
        P.loc[out, "LightGBM"] = g.predict(blk[FEATS].values)
        imp_all.setdefault(s, []).append(g.feature_importances_)

        c = lgb_clf().fit(X, (y > 0).astype(int))
        P.loc[out, "P(up) LightGBM"] = c.predict_proba(blk[FEATS].values)[:, 1]

        # ARIMA on returns: order chosen once on the first training window, coefficients refitted
        # every block, one-step-ahead forecasts through the block with fixed coefficients
        r_hist = f["ret_lag0"]
        r_train = r_hist[r_hist.index <= start]
        if arima_order is None:
            arima_order = select_arima(r_train.iloc[-1500:])
            print("ARIMA order:", arima_order)
        res = ARIMA(r_train.iloc[-1500:].values, order=arima_order, trend="c").fit()
        r_upto = r_hist[r_hist.index <= blk.index.max()]
        res_all = res.apply(r_upto.iloc[-(1500 + len(blk)):].values)
        one_step = res_all.predict(start=len(r_upto.iloc[-(1500 + len(blk)):]) - len(blk) + 1,
                                   end=len(r_upto.iloc[-(1500 + len(blk)):]))     # forecasts for days after each blk row
        P.loc[out, "ARIMA"] = one_step[-len(blk):]
    print(f"fast models done ({time.time() - t0:.0f}s)")

    # ---- LSTM, refitted every LSTM_REFIT_DAYS
    full = f.copy()
    Xs_all = full[LSTM_COLS].values
    pos = {d: i for i, d in enumerate(full.index)}
    lpts = refit_points(test.index, LSTM_REFIT_DAYS)
    if FAST:
        lpts = lpts[:1]
    for j, start in enumerate(lpts):
        end = lpts[j + 1] if j + 1 < len(lpts) else test.index.max() + pd.Timedelta(days=1)
        blk = test[(test.index >= start) & (test.index < end)]
        tr_idx = np.array([pos[d] for d in full.index[full.index < start] if pos[d] >= LOOKBACK - 1])
        sc = StandardScaler().fit(Xs_all[tr_idx])
        Xs = sc.transform(Xs_all)
        ysc = StandardScaler().fit(full["target_ret"].values[tr_idx].reshape(-1, 1))
        y_tr = ysc.transform(full["target_ret"].values[tr_idx].reshape(-1, 1)).ravel()
        X_tr = lstm_windows(Xs, tr_idx)
        n_val = int(len(X_tr) * 0.1)
        tf.keras.utils.set_random_seed(SEED)
        m = build_lstm(len(LSTM_COLS))
        m.fit(X_tr[:-n_val], y_tr[:-n_val], validation_data=(X_tr[-n_val:], y_tr[-n_val:]),
              epochs=8 if FAST else 40, batch_size=64, verbose=0,
              callbacks=[EarlyStopping(patience=6, restore_best_weights=True)])
        te_idx = np.array([pos[d] for d in blk.index])
        pr = ysc.inverse_transform(m.predict(lstm_windows(Xs, te_idx), verbose=0)).ravel()
        P.loc[P.index.isin(blk.index + pd.Timedelta(days=1)), "LSTM"] = pr
    print(f"LSTM done ({time.time() - t0:.0f}s)")

    P["Ensemble"] = P[["ARIMA", "Ridge", "LightGBM", "LSTM"]].mean(axis=1, skipna=True)
    P = P.dropna(subset=["ARIMA", "Ridge", "LightGBM"])

    # ---- scoring
    e_naive = P["actual_ret"] - 0.0
    for mname in RET_MODELS:
        e = P["actual_ret"] - P[mname]
        ok = ~e.isna()
        price_pred = P["prev_close"] * np.exp(P[mname])
        row = {"Symbol": s, "Model": mname, "Test days": int(ok.sum())}
        row.update(price_metrics(P.loc[ok, "actual_close"], price_pred[ok]))
        sse = np.sum(e[ok] ** 2)
        sse_n = np.sum(e_naive[ok] ** 2)
        row["R2_oos vs naive %"] = (1 - sse / sse_n) * 100
        if mname != "Naive (tomorrow = today)":
            row["DM p-value vs naive"] = dm_test(e[ok].values, e_naive[ok].values)
            hit = np.sign(P.loc[ok, mname]) == np.sign(P.loc[ok, "actual_ret"])
            row["Direction acc %"] = hit.mean() * 100
            row["Direction p-value (vs 50%)"] = stats.binomtest(int(hit.sum()), int(ok.sum()), 0.5,
                                                                alternative="greater").pvalue
        rows.append(row)

    up = (P["actual_ret"] > 0).astype(int)
    pu = P["P(up) LightGBM"]
    hit = ((pu > 0.5).astype(int) == up)
    dir_rows.append({"Symbol": s, "Test days": len(P), "Up days %": up.mean() * 100,
                     "Always-up accuracy %": up.mean() * 100,
                     "LightGBM classifier accuracy %": hit.mean() * 100,
                     "AUC": roc_auc_score(up, pu),
                     "p-value (accuracy > 50%)": stats.binomtest(int(hit.sum()), len(hit), 0.5,
                                                                 alternative="greater").pvalue})
    preds_all[s] = P
    P.to_csv(os.path.join(OUT, f"predictions_{s}.csv"))

    # ---- volatility (next 7 days), refit every REFIT_DAYS; training rows must end before refit day
    fv = f.dropna(subset=VOL_FEATS + ["target_vol"])
    tv = fv[(fv.index >= TEST_START - pd.Timedelta(days=1))]
    V = pd.DataFrame(index=tv.index, data={"actual": tv["target_vol"].values})
    for mname in ["Naive (last 7 days)", "HAR regression", "LightGBM"]:
        V[mname] = np.nan
    for j, start in enumerate(refit_points(tv.index, REFIT_DAYS)):
        nxt = refit_points(tv.index, REFIT_DAYS)
        end = nxt[j + 1] if j + 1 < len(nxt) else tv.index.max() + pd.Timedelta(days=1)
        blk = tv[(tv.index >= start) & (tv.index < end)]
        tr = fv[fv.index <= start - pd.Timedelta(days=VOL_H)]     # their 7-day targets are fully known
        out = V.index.isin(blk.index)
        V.loc[out, "Naive (last 7 days)"] = blk["rv_w"].values
        Xh = np.log(tr[["rv_d", "rv_w", "rv_m"]].clip(lower=1e-5))
        har = LinearRegression().fit(Xh, np.log(tr["target_vol"]))
        V.loc[out, "HAR regression"] = np.exp(har.predict(np.log(blk[["rv_d", "rv_w", "rv_m"]].clip(lower=1e-5))))
        gv = lgb_reg().fit(tr[VOL_FEATS], np.log(tr["target_vol"]))
        V.loc[out, "LightGBM"] = np.exp(gv.predict(blk[VOL_FEATS]))
    V = V.dropna()
    sse_n = np.sum((np.log(V["actual"]) - np.log(V["Naive (last 7 days)"])) ** 2)
    for mname in ["Naive (last 7 days)", "HAR regression", "LightGBM"]:
        le = np.log(V["actual"]) - np.log(V[mname])
        vol_rows.append({"Symbol": s, "Model": mname, "Test days": len(V),
                         "MAE (daily vol, %)": np.mean(np.abs(V["actual"] - V[mname])) * 100,
                         "RMSE log-vol": np.sqrt(np.mean(le ** 2)),
                         "R2_oos vs naive %": (1 - np.sum(le ** 2) / sse_n) * 100,
                         "DM p-value vs naive": np.nan if mname.startswith("Naive") else dm_test(
                             le.values, (np.log(V["actual"]) - np.log(V["Naive (last 7 days)"])).values)})
    vol_preds_all[s] = V
    V.to_csv(os.path.join(OUT, f"volatility_predictions_{s}.csv"))

metrics = pd.DataFrame(rows)
metrics.to_csv(os.path.join(OUT, "01_return_and_price_metrics.csv"), index=False)
direction = pd.DataFrame(dir_rows)
direction.to_csv(os.path.join(OUT, "02_direction_classifier.csv"), index=False)
vol = pd.DataFrame(vol_rows)
vol.to_csv(os.path.join(OUT, "03_volatility_metrics.csv"), index=False)
pd.set_option("display.width", 200)
print("\n", metrics.round(4).to_string(index=False))
print("\n", direction.round(4).to_string(index=False))
print("\n", vol.round(4).to_string(index=False))

# ---------------------------------------------------------------- figures
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figures  # noqa: E402
make_figures.main()

print(f"\nDone in {time.time() - t0:.0f}s. Tables in {OUT}, figures in {FIG}")
