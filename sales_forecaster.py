
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save figures, don't block with windows
import matplotlib.pyplot as plt
import lightgbm as lgb

CSV = "train.csv"
TRAIN_START = "2015-01-01"    # older rows are mostly pre-opening zeros; also keeps training fast
TEST_DAYS = 28                # last 4 weeks = never-seen test weeks
VAL_DAYS = 28                 # the 4 weeks before that = validation (early stopping only)
SEED = 42

# ---------------------------------------------------------------
# STEP 1: Load
# ---------------------------------------------------------------
df = pd.read_csv(CSV, parse_dates=["date"],
                 usecols=["date", "store_nbr", "family", "sales", "onpromotion"])
print("Shape:", df.shape)                                        # ~ (3000888, 5)
print("Date range:", df["date"].min().date(), "->", df["date"].max().date())
print("Stores:", df["store_nbr"].nunique(), "| Product families:", df["family"].nunique())

# ---------------------------------------------------------------
# STEP 2: Plot it and spot the weekly pattern
# ---------------------------------------------------------------
daily = df.groupby("date")["sales"].sum()
by_dow = daily.groupby(daily.index.dayofweek).mean()
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
ax[0].plot(daily.index, daily.values, lw=0.5, alpha=0.6, label="daily total")
ax[0].plot(daily.index, daily.rolling(28).mean(), lw=2, label="28-day average")
ax[0].set_title("Total sales per day (all stores, all families)"); ax[0].legend()
last = daily.iloc[-84:]
ax[1].plot(last.index, last.values, marker="o", ms=3)
ax[1].set_title("Last 12 weeks: the weekly cycle repeats")
ax[1].tick_params(axis="x", rotation=30)
ax[2].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], by_dow.values)
ax[2].set_title("Average daily total by weekday")
plt.tight_layout()
plt.savefig("eda_sales_patterns.png", dpi=150)
plt.close()
print("\nAverage daily total by weekday (Mon..Sun):")
print(by_dow.round(0).to_string())

# ---------------------------------------------------------------
# STEP 3: Build a complete store x family x date grid
# Some dates (e.g. Dec 25) are missing from the file. If we shifted by ROWS, a
# "7 days ago" lag would silently point to the wrong day. So fill the gaps first.
# ---------------------------------------------------------------
df["present"] = 1
dates = pd.date_range(df["date"].min(), df["date"].max())
grid = pd.MultiIndex.from_product(
    [sorted(df["store_nbr"].unique()), sorted(df["family"].unique()), dates],
    names=["store_nbr", "family", "date"])
df = df.set_index(["store_nbr", "family", "date"]).reindex(grid)
df["present"] = df["present"].fillna(0).astype(int)
df["sales"] = df["sales"].fillna(0.0)
df["onpromotion"] = df["onpromotion"].fillna(0)
df = df.reset_index()           # already ordered by store, family, date

# ---------------------------------------------------------------
# STEP 4: Features. Every sales feature looks back at least 7 days, so this is
# a "7 days ahead" forecast: only sales known a week earlier are used.
# ---------------------------------------------------------------
g = df.groupby(["store_nbr", "family"], sort=False)["sales"]
df["lag_7"] = g.shift(7)
df["lag_28"] = g.shift(28)
df["roll_mean_7"] = g.transform(lambda s: s.shift(7).rolling(7).mean())
df["roll_mean_28"] = g.transform(lambda s: s.shift(7).rolling(28).mean())
df["dow"] = df["date"].dt.dayofweek
df["day_of_month"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["store_nbr"] = df["store_nbr"].astype("category")
df["family"] = df["family"].astype("category")

FEATURES = ["lag_7", "lag_28", "roll_mean_7", "roll_mean_28",
            "dow", "day_of_month", "month", "onpromotion", "store_nbr", "family"]

# ---------------------------------------------------------------
# STEP 5: Time-based split (NO random split)
#   train      : TRAIN_START .. up to validation window
#   validation : 4 weeks before the test window (early stopping only)
#   test       : final 4 weeks, never seen in training or tuning
# ---------------------------------------------------------------
data = df[df["present"] == 1].dropna(subset=["lag_7", "lag_28", "roll_mean_7", "roll_mean_28"])
test_start = data["date"].max() - pd.Timedelta(days=TEST_DAYS - 1)
val_start = test_start - pd.Timedelta(days=VAL_DAYS)
train = data[(data["date"] >= TRAIN_START) & (data["date"] < val_start)]
val = data[(data["date"] >= val_start) & (data["date"] < test_start)]
test = data[data["date"] >= test_start].copy()
print(f"\nTrain: {train['date'].min().date()} -> {train['date'].max().date()} ({len(train):,} rows)")
print(f"Valid: {val['date'].min().date()} -> {val['date'].max().date()} ({len(val):,} rows)")
print(f"Test : {test['date'].min().date()} -> {test['date'].max().date()} ({len(test):,} rows)")

# ---------------------------------------------------------------
# STEP 6: Baseline ("same as last week") and the model
# Model trains on log1p(sales): sales are skewed and errors are relative.
# ---------------------------------------------------------------
test["baseline"] = test["lag_7"]

params = dict(objective="regression", metric="l2", learning_rate=0.05, num_leaves=63,
              bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
              seed=SEED, verbose=-1)
dtrain = lgb.Dataset(train[FEATURES], label=np.log1p(train["sales"]))
dval = lgb.Dataset(val[FEATURES], label=np.log1p(val["sales"]), reference=dtrain)
model = lgb.train(params, dtrain, num_boost_round=1000, valid_sets=[dval],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])
print("Best iteration:", model.best_iteration)
test["pred"] = np.expm1(model.predict(test[FEATURES], num_iteration=model.best_iteration)).clip(min=0)


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"MAE": np.abs(y - p).mean(),
            "RMSE": np.sqrt(((y - p) ** 2).mean()),
            "RMSLE": np.sqrt(((np.log1p(p) - np.log1p(y)) ** 2).mean()),
            "WAPE %": 100 * np.abs(y - p).sum() / y.sum()}


res = pd.DataFrame({"Baseline (same as last week)": metrics(test["sales"], test["baseline"]),
                    "LightGBM": metrics(test["sales"], test["pred"])}).T
res.loc["Improvement %"] = 100 * (1 - res.loc["LightGBM"] / res.loc["Baseline (same as last week)"])
print("\n=== TEST RESULTS (lower is better) ===")
print(res.round(3).to_string())
res.round(3).to_csv("results.csv")

# Per product family: where does the model help, and where not?
test["se_model"] = (np.log1p(test["pred"]) - np.log1p(test["sales"])) ** 2
test["se_base"] = (np.log1p(test["baseline"]) - np.log1p(test["sales"])) ** 2
fam = test.groupby("family", observed=True)[["se_model", "se_base"]].mean() ** 0.5
fam.columns = ["RMSLE model", "RMSLE baseline"]
fam["Model better"] = fam["RMSLE model"] < fam["RMSLE baseline"]
print(f"\nModel beats baseline in {int(fam['Model better'].sum())} of {len(fam)} product families (RMSLE).")
fam.round(3).sort_values("RMSLE model").to_csv("results_by_family.csv")

# ---------------------------------------------------------------
# STEP 7: Plots - forecast vs actual, and feature importance
# ---------------------------------------------------------------
tot = test.groupby("date")[["sales", "pred", "baseline"]].sum()
plt.figure(figsize=(11, 4.5))
plt.plot(tot.index, tot["sales"], marker="o", label="Actual", color="black")
plt.plot(tot.index, tot["pred"], marker="o", label="LightGBM")
plt.plot(tot.index, tot["baseline"], marker="o", ls="--", label="Baseline (last week)")
plt.title("Held-out last 4 weeks: total daily sales"); plt.legend(); plt.xticks(rotation=30)
plt.tight_layout(); plt.savefig("forecast_vs_actual.png", dpi=150); plt.close()

imp = pd.Series(model.feature_importance(importance_type="gain"), index=FEATURES)
imp = (imp / imp.sum() * 100).sort_values()
plt.figure(figsize=(7, 4.5))
imp.plot.barh()
plt.xlabel("Share of total gain (%)"); plt.title("Feature importance")
plt.tight_layout(); plt.savefig("feature_importance.png", dpi=150); plt.close()
print("\nFeature importance (% of gain):")
print(imp.sort_values(ascending=False).round(1).to_string())
print("\nSaved: eda_sales_patterns.png, forecast_vs_actual.png, feature_importance.png, "
      "results.csv, results_by_family.csv")