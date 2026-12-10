# -*- coding: utf-8 -*-
"""
CCDS 436 - Blockchain & Data Analytics - Final Project
Cryptocurrency Price Prediction Using Regression Models, ARIMA Models and LSTM

Coins   : Bitcoin (BTC), Ethereum (ETH), Litecoin (LTC), XRP (XRP), Binance Coin (BNB)
Dataset : "Cryptocurrency Historical Prices" (Kaggle, sudalairajkumar), daily data
          https://www.kaggle.com/datasets/sudalairajkumar/cryptocurrencypricehistory
Input   : crypto_dataset.csv  (the five Kaggle coin files stacked into one file)
Task    : predict the NEXT DAY closing price (one-step-ahead forecast)

How to run:
    pip install pandas numpy matplotlib scikit-learn statsmodels tensorflow
    python crypto_price_prediction.py

Outputs (created next to this script):
    figures/*.png              EDA and result charts
    outputs/*.csv              statistics, model orders, metrics, predictions
"""

import os
import warnings
import itertools

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 0. Settings
# ----------------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE, "crypto_dataset.csv")
FIG_DIR = os.path.join(BASE, "figures")
OUT_DIR = os.path.join(BASE, "outputs")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

COINS = ["BTC", "ETH", "LTC", "XRP", "BNB"]
COIN_NAMES = {"BTC": "Bitcoin", "ETH": "Ethereum", "LTC": "Litecoin",
              "XRP": "XRP", "BNB": "Binance Coin"}

TEST_SIZE = 0.20        # last 20% of each coin's history is the test set
LOOKBACK = 60           # LSTM looks at the previous 60 days
LSTM_EPOCHS = 60
LSTM_BATCH = 32

# Chart style (one fixed colour per coin / per model, same in every figure)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COIN_COLOR = {"BTC": "#2a78d6", "ETH": "#eb6834", "LTC": "#1baf7a", "XRP": "#eda100", "BNB": "#e87ba4"}
MODEL_COLOR = {"Linear Regression": "#2a78d6", "Random Forest": "#eda100",
               "ARIMA": "#eb6834", "LSTM": "#1baf7a", "LSTM (price-level input)": "#e87ba4"}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "font.size": 10, "legend.frameon": False, "lines.linewidth": 1.6, "figure.dpi": 110,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name), dpi=180, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------------
raw = pd.read_csv(DATA_FILE)
print("Raw shape:", raw.shape)
print(raw.head())

# ----------------------------------------------------------------------------
# 2. Data preparation and preprocessing
# ----------------------------------------------------------------------------
df = raw.copy()
df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()      # keep the day, drop 23:59:59
df = df.drop(columns=["SNo"])                               # row counter, no information
df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

quality = []
for sym in COINS:
    d = df[df["Symbol"] == sym]
    full_range = pd.date_range(d["Date"].min(), d["Date"].max(), freq="D")
    quality.append({
        "Symbol": sym, "Name": COIN_NAMES[sym], "Rows": len(d),
        "Start": d["Date"].min().date(), "End": d["Date"].max().date(),
        "Missing values": int(d.isna().sum().sum()),
        "Duplicate dates": int(d["Date"].duplicated().sum()),
        "Missing days": int(len(full_range) - d["Date"].nunique()),
        "Zero-volume days": int((d["Volume"] == 0).sum()),
        "Non-positive prices": int((d[["Open", "High", "Low", "Close"]] <= 0).sum().sum()),
    })
quality = pd.DataFrame(quality)
quality.to_csv(os.path.join(OUT_DIR, "01_data_quality.csv"), index=False)
print("\nData quality check\n", quality.to_string(index=False))

# one clean daily Close series per coin
series = {}
for sym in COINS:
    d = df[df["Symbol"] == sym].drop_duplicates("Date").set_index("Date")
    d = d.asfreq("D")                       # make the calendar explicit
    d[["Open", "High", "Low", "Close", "Volume", "Marketcap"]] = \
        d[["Open", "High", "Low", "Close", "Volume", "Marketcap"]].ffill()
    series[sym] = d

close = pd.DataFrame({s: series[s]["Close"] for s in COINS})
returns = close.pct_change()

# ----------------------------------------------------------------------------
# 3. Exploratory data analysis
# ----------------------------------------------------------------------------
stats = []
for sym in COINS:
    c = close[sym].dropna()
    r = returns[sym].dropna()
    stats.append({
        "Symbol": sym, "Days": len(c),
        "Min close": c.min(), "Max close": c.max(), "Mean close": c.mean(),
        "Median close": c.median(), "Std close": c.std(),
        "Mean daily return %": r.mean() * 100, "Std daily return %": r.std() * 100,
        "Worst day %": r.min() * 100, "Best day %": r.max() * 100,
        "Return skewness": r.skew(), "Return kurtosis": r.kurt(),
    })
stats = pd.DataFrame(stats)
stats.to_csv(os.path.join(OUT_DIR, "02_summary_statistics.csv"), index=False)
print("\nSummary statistics\n", stats.round(4).to_string(index=False))

# Fig 1 - closing price of each coin (separate panels: the price scales differ a lot)
fig, axes = plt.subplots(5, 1, figsize=(9, 11), sharex=True)
for ax, sym in zip(axes, COINS):
    ax.plot(close.index, close[sym], color=COIN_COLOR[sym])
    ax.set_title(f"{COIN_NAMES[sym]} ({sym})")
    ax.set_ylabel("Close (USD)")
axes[-1].xaxis.set_major_locator(mdates.YearLocator())
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.suptitle("Daily closing price of the five coins", x=0.02, ha="left", fontsize=14, fontweight="bold")
fig.tight_layout()
save(fig, "fig01_close_prices.png")

# Fig 2 - growth of 100 USD from the first day all five coins exist (log scale)
common = close.dropna()
idx100 = common / common.iloc[0] * 100
fig, ax = plt.subplots(figsize=(9, 4.8))
for sym in COINS:
    ax.plot(idx100.index, idx100[sym], color=COIN_COLOR[sym], label=sym)
ax.set_yscale("log")
ax.set_ylabel("Value of 100 USD (log scale)")
ax.set_title(f"Growth of 100 USD invested on {common.index[0].date()}")
ax.legend(ncol=5, loc="upper left")
save(fig, "fig02_indexed_growth.png")

# Fig 3 - distribution of daily returns
fig, axes = plt.subplots(1, 5, figsize=(13, 3.2), sharey=True)
for ax, sym in zip(axes, COINS):
    r = returns[sym].dropna() * 100
    ax.hist(r.clip(-25, 25), bins=60, color=COIN_COLOR[sym], edgecolor=SURFACE, linewidth=0.3)
    ax.set_title(sym)
    ax.set_xlabel("Daily return (%)")
axes[0].set_ylabel("Number of days")
fig.suptitle("Distribution of daily returns (clipped at +/-25%)", x=0.02, ha="left",
             fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "fig03_return_distributions.png")

# Fig 4 - correlation of daily returns
corr = returns.dropna().corr()
corr.to_csv(os.path.join(OUT_DIR, "03_return_correlation.csv"))
fig, ax = plt.subplots(figsize=(5.6, 4.8))
im = ax.imshow(corr.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(5)); ax.set_xticklabels(COINS)
ax.set_yticks(range(5)); ax.set_yticklabels(COINS)
ax.grid(False)
for i in range(5):
    for j in range(5):
        v = corr.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="#ffffff" if v > 0.6 else INK)
ax.set_title("Correlation of daily returns")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
save(fig, "fig04_return_correlation.png")

# Fig 5 - 30-day rolling volatility
vol30 = returns.rolling(30).std() * 100
fig, axes = plt.subplots(5, 1, figsize=(9, 9), sharex=True, sharey=True)
for ax, sym in zip(axes, COINS):
    ax.plot(vol30.index, vol30[sym], color=COIN_COLOR[sym])
    ax.set_title(sym)
    ax.set_ylabel("Std (%)")
fig.suptitle("30-day rolling volatility of daily returns", x=0.02, ha="left", fontsize=14, fontweight="bold")
fig.tight_layout()
save(fig, "fig05_rolling_volatility.png")

# Stationarity (Augmented Dickey-Fuller) - needed to choose d for ARIMA
adf_rows = []
for sym in COINS:
    lp = np.log(close[sym].dropna())
    for label, x in [("log price", lp), ("first difference of log price", lp.diff().dropna())]:
        stat, p = adfuller(x, autolag="AIC")[:2]
        adf_rows.append({"Symbol": sym, "Series": label, "ADF statistic": stat, "p-value": p,
                         "Stationary at 5%": "Yes" if p < 0.05 else "No"})
adf = pd.DataFrame(adf_rows)
adf.to_csv(os.path.join(OUT_DIR, "04_adf_test.csv"), index=False)
print("\nADF test\n", adf.round(4).to_string(index=False))

# Fig 6 - ACF / PACF of Bitcoin log returns
btc_dlog = np.log(close["BTC"].dropna()).diff().dropna()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
plot_acf(btc_dlog, lags=30, ax=axes[0], color=COIN_COLOR["BTC"], vlines_kwargs={"colors": COIN_COLOR["BTC"]})
plot_pacf(btc_dlog, lags=30, ax=axes[1], color=COIN_COLOR["BTC"], vlines_kwargs={"colors": COIN_COLOR["BTC"]})
axes[0].set_title("ACF - Bitcoin daily log returns"); axes[1].set_title("PACF - Bitcoin daily log returns")
for ax in axes:
    ax.set_ylim(-0.2, 0.2); ax.set_xlabel("Lag (days)")
fig.tight_layout()
save(fig, "fig06_btc_acf_pacf.png")


# ----------------------------------------------------------------------------
# 4. Modelling helpers
# ----------------------------------------------------------------------------
def metrics(y_true, y_pred, prev_close):
    """Error measures on the test set. prev_close = actual close of the day before."""
    y_true, y_pred, prev_close = map(np.asarray, (y_true, y_pred, prev_close))
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    # did the model get the direction (up / down versus yesterday) right?
    da = np.mean(np.sign(y_true - prev_close) == np.sign(y_pred - prev_close)) * 100
    return {"RMSE": rmse, "MAE": mae, "MAPE %": mape, "R2": r2, "Direction acc %": da}


def make_features(c):
    """Features known at the end of day t, used to predict the close of day t+1."""
    f = pd.DataFrame(index=c.index)
    for lag in range(0, 7):
        f[f"close_lag{lag}"] = c.shift(lag)
    f["ma7"] = c.rolling(7).mean()
    f["ma30"] = c.rolling(30).mean()
    f["std7"] = c.rolling(7).std()
    f["target"] = c.shift(-1)
    return f.dropna()


def select_arima_order(train_log):
    """Small grid search on the training data, lowest AIC wins. d = 1 (see ADF test)."""
    best = (None, np.inf)
    for p, q in itertools.product(range(0, 4), range(0, 4)):
        try:
            res = ARIMA(train_log, order=(p, 1, q)).fit()
            if res.aic < best[1]:
                best = ((p, 1, q), res.aic)
        except Exception:
            continue
    return best


def make_windows(arr, lookback):
    X, y = [], []
    for i in range(lookback, len(arr)):
        X.append(arr[i - lookback:i])
        y.append(arr[i])
    return np.array(X)[..., None], np.array(y)


def build_lstm(lookback):
    model = Sequential([
        Input(shape=(lookback, 1)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def fit_lstm(X_tr, y_tr, X_te):
    """Train with early stopping (last 10% of the training windows = validation)."""
    n_val = int(len(X_tr) * 0.10)
    tf.keras.utils.set_random_seed(SEED)
    model = build_lstm(X_tr.shape[1])
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    hist = model.fit(X_tr[:-n_val], y_tr[:-n_val], validation_data=(X_tr[-n_val:], y_tr[-n_val:]),
                     epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH, shuffle=True, callbacks=[es], verbose=0)
    return model.predict(X_te, verbose=0).ravel(), hist.history


# ----------------------------------------------------------------------------
# 5. Train and evaluate the three algorithms on every coin
# ----------------------------------------------------------------------------
ALL_MODELS = ["Naive (yesterday)", "Linear Regression", "Random Forest", "ARIMA", "LSTM", "LSTM (price-level input)"]
all_metrics, arima_orders, histories, predictions = [], [], {}, {}

for sym in COINS:
    print(f"\n================ {COIN_NAMES[sym]} ({sym}) ================")
    c = close[sym].dropna()
    n = len(c)
    n_test = int(round(n * TEST_SIZE))
    split_date = c.index[n - n_test]            # first day of the test set
    test_idx = c.index[n - n_test:]
    y_test = c.loc[test_idx]
    prev = c.shift(1).loc[test_idx]             # yesterday's actual close
    print(f"rows={n}  train={n - n_test}  test={n_test}  test starts {split_date.date()}")

    pred = pd.DataFrame({"Actual": y_test})
    pred["Naive (yesterday)"] = prev            # benchmark: tomorrow = today

    # ---- 5.1 Regression models -------------------------------------------
    feat = make_features(c)
    feat.index = feat.index + pd.Timedelta(days=1)      # index = the day being predicted
    Xtr, ytr = feat.loc[feat.index < split_date].drop(columns="target"), feat.loc[feat.index < split_date, "target"]
    Xte = feat.loc[test_idx].drop(columns="target")

    lin = LinearRegression().fit(Xtr, ytr)
    pred["Linear Regression"] = lin.predict(Xte)

    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1).fit(Xtr, ytr)
    pred["Random Forest"] = rf.predict(Xte)

    # ---- 5.2 ARIMA --------------------------------------------------------
    logc = np.log(c)
    train_log = logc.iloc[:n - n_test]
    order, aic = select_arima_order(train_log)
    res_train = ARIMA(train_log, order=order).fit()
    # keep the coefficients estimated on the training data and roll through the
    # whole series: each test-day prediction uses only prices up to the day before
    res_full = res_train.apply(logc)
    arima_log_pred = res_full.predict(start=n - n_test, end=n - 1)
    pred["ARIMA"] = np.exp(arima_log_pred.values)
    arima_orders.append({"Symbol": sym, "Order (p,d,q)": str(order), "AIC (train)": aic})
    print("ARIMA order:", order, " AIC:", round(aic, 1))

    # ---- 5.3 LSTM ---------------------------------------------------------
    # (a) LSTM on daily log returns - the main LSTM model.
    #     Returns are stationary (ADF test), so the network sees test inputs in the
    #     same range as the training inputs. Predicted price = yesterday * exp(return).
    logret = logc.diff().dropna()
    ret_scaler = StandardScaler()
    ret_scaler.fit(logret.loc[logret.index < split_date].values.reshape(-1, 1))   # training data only
    ret_scaled = ret_scaler.transform(logret.values.reshape(-1, 1)).ravel()
    X_all, y_all = make_windows(ret_scaled, LOOKBACK)
    target_dates = logret.index[LOOKBACK:]
    tr_mask = target_dates < split_date
    lstm_ret_scaled, histories[sym] = fit_lstm(X_all[tr_mask], y_all[tr_mask], X_all[~tr_mask])
    lstm_ret = ret_scaler.inverse_transform(lstm_ret_scaled.reshape(-1, 1)).ravel()
    pred["LSTM"] = prev.values * np.exp(lstm_ret)
    print("LSTM (returns) epochs run:", len(histories[sym]["loss"]))

    # (b) LSTM on the (log) price level, kept for comparison. Min-max scaling is
    #     fitted on the training prices, so test prices above the training maximum
    #     fall outside the range the network has seen.
    lvl_scaler = MinMaxScaler()
    lvl_scaler.fit(train_log.values.reshape(-1, 1))
    lvl_scaled = lvl_scaler.transform(logc.values.reshape(-1, 1)).ravel()
    X_all, y_all = make_windows(lvl_scaled, LOOKBACK)
    target_dates = c.index[LOOKBACK:]
    tr_mask = target_dates < split_date
    lstm_lvl_scaled, hist_lvl = fit_lstm(X_all[tr_mask], y_all[tr_mask], X_all[~tr_mask])
    pred["LSTM (price-level input)"] = np.exp(lvl_scaler.inverse_transform(lstm_lvl_scaled.reshape(-1, 1)).ravel())
    print("LSTM (price level) epochs run:", len(hist_lvl["loss"]))

    # ---- 5.4 Evaluation ---------------------------------------------------
    for m in ALL_MODELS:
        row = {"Symbol": sym, "Model": m}
        row.update(metrics(pred["Actual"], pred[m], prev))
        all_metrics.append(row)
    predictions[sym] = pred
    pred.to_csv(os.path.join(OUT_DIR, f"predictions_{sym}.csv"))
    print(pd.DataFrame([r for r in all_metrics if r["Symbol"] == sym]).drop(columns="Symbol").round(4).to_string(index=False))

metrics_df = pd.DataFrame(all_metrics)
metrics_df.loc[metrics_df["Model"] == "Naive (yesterday)", "Direction acc %"] = np.nan   # not defined: it predicts "no change"
metrics_df.to_csv(os.path.join(OUT_DIR, "05_model_metrics.csv"), index=False)
pd.DataFrame(arima_orders).to_csv(os.path.join(OUT_DIR, "06_arima_orders.csv"), index=False)

# best model per coin (lowest RMSE among the fitted models, benchmark excluded)
fitted = metrics_df[metrics_df["Model"] != "Naive (yesterday)"]
best = fitted.loc[fitted.groupby("Symbol")["RMSE"].idxmin(), ["Symbol", "Model", "RMSE", "MAPE %"]]
best.to_csv(os.path.join(OUT_DIR, "07_best_model_per_coin.csv"), index=False)
print("\nBest model per coin (lowest RMSE)\n", best.round(4).to_string(index=False))

# ----------------------------------------------------------------------------
# 6. Result charts
# ----------------------------------------------------------------------------
MAIN_MODELS = ["Linear Regression", "ARIMA", "LSTM"]

# Fig 7 - train / test split (Bitcoin)
c = close["BTC"].dropna()
n_test = int(round(len(c) * TEST_SIZE))
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(c.index[:-n_test], c.iloc[:-n_test], color=COIN_COLOR["BTC"], label="Training set (80%)")
ax.plot(c.index[-n_test:], c.iloc[-n_test:], color="#eb6834", label="Test set (20%)")
ax.axvline(c.index[-n_test], color=AXIS, linestyle="--", linewidth=1)
ax.set_title("Bitcoin: chronological train / test split")
ax.set_ylabel("Close (USD)")
ax.legend(loc="upper left")
save(fig, "fig07_train_test_split_btc.png")

# Fig 8-12 - actual vs predicted on the test set, one figure per coin
for k, sym in enumerate(COINS):
    p = predictions[sym]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for ax, data, title in [(axes[0], p, "Whole test period"), (axes[1], p.iloc[-60:], "Last 60 days")]:
        ax.plot(data.index, data["Actual"], color=INK, linewidth=2.0, label="Actual")
        for m in MAIN_MODELS:
            ax.plot(data.index, data[m], color=MODEL_COLOR[m], linewidth=1.3, label=m)
        ax.set_title(title)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y" if ax is axes[0] else "%d %b"))
        ax.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Close (USD)")
    axes[0].legend(loc="upper left")
    fig.suptitle(f"{COIN_NAMES[sym]} ({sym}): actual vs predicted next-day close", x=0.02, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, f"fig{8 + k:02d}_predictions_{sym}.png")

# Fig 13 - MAPE by coin: the three algorithms against the naive benchmark
order_models = ["Naive (yesterday)", "Linear Regression", "ARIMA", "LSTM"]
colors = {"Naive (yesterday)": MUTED, **MODEL_COLOR}
piv = metrics_df.pivot(index="Symbol", columns="Model", values="MAPE %").loc[COINS, order_models]
fig, ax = plt.subplots(figsize=(10, 4.6))
w = 0.2
x = np.arange(len(COINS))
for i, m in enumerate(order_models):
    bars = ax.bar(x + (i - 1.5) * w, piv[m].values, width=w * 0.9, color=colors[m], label=m)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.2f}",
                ha="center", va="bottom", fontsize=7.5, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(COINS)
ax.set_ylabel("MAPE (%) - lower is better")
ax.set_title("Test-set MAPE of the three algorithms and the naive benchmark")
ax.grid(axis="x", visible=False)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
save(fig, "fig13_mape_comparison.png")

# Fig 14 - LSTM learning curves
fig, axes = plt.subplots(1, 5, figsize=(14, 3), sharey=False)
for ax, sym in zip(axes, COINS):
    h = histories[sym]
    ax.plot(h["loss"], color=COIN_COLOR[sym], label="Training loss")
    ax.plot(h["val_loss"], color=INK2, linestyle="--", label="Validation loss")
    ax.set_yscale("log"); ax.set_title(sym); ax.set_xlabel("Epoch")
axes[0].set_ylabel("MSE (scaled, log axis)")
axes[0].legend(fontsize=8)
fig.suptitle("LSTM learning curves (model on daily returns)", x=0.02, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
save(fig, "fig14_lstm_learning_curves.png")

# Fig 15 - why models trained on price levels fail when the price leaves the training range
p = predictions["BTC"]
c = close["BTC"].dropna()
train_max = c.iloc[:len(c) - len(p)].max()
fig, ax = plt.subplots(figsize=(9.5, 4.4))
ax.plot(p.index, p["Actual"], color=INK, linewidth=2.0, label="Actual")
ax.plot(p.index, p["LSTM"], color=MODEL_COLOR["LSTM"], linewidth=1.3, label="LSTM (returns)")
ax.plot(p.index, p["LSTM (price-level input)"], color=MODEL_COLOR["LSTM (price-level input)"], linewidth=1.3,
        label="LSTM (price-level input)")
ax.plot(p.index, p["Random Forest"], color=MODEL_COLOR["Random Forest"], linewidth=1.3, label="Random Forest")
ax.axhline(train_max, color=AXIS, linestyle="--", linewidth=1)
ax.annotate(f"Highest price in the training set ({train_max:,.0f} USD)", (p.index[5], train_max),
            xytext=(0, 5), textcoords="offset points", color=INK2, fontsize=9)
ax.set_ylabel("Close (USD)")
ax.set_title("Bitcoin test period: models built on price levels cannot follow prices above the training range")
ax.legend(loc="upper left")
save(fig, "fig15_btc_extrapolation.png")

print("\nDone. Figures in", FIG_DIR, "- tables in", OUT_DIR)
