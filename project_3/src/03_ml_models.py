# 03_ml_models.py
# Machine learning forecasts for FOODS products in store CA_1,
# tested on the same 3 windows of 28 days as the baselines (02_baselines.py).
#
# How to run (from the project_3 folder, after 01 and 02):
#     uv run --with duckdb --with pandas --with scikit-learn src/03_ml_models.py
#
# Input:  clean.sales_daily in data/m5.duckdb
#         exports/baseline_results.csv (to compare with the baselines)
# Output: exports/ml_results.csv
#         exports/ridge_coefficients.csv (what drives demand)
#         exports/forecasts_last_window.csv (forecasts of the last window,
#                                            used by 04_purchase_simulation.py)
#
# Models:
#     Ridge             = linear regression with L2 regularization (Module 6)
#     Lasso             = linear regression with L1 regularization (Module 6)
#     Gradient boosting = many small decision trees, each fixing the errors
#                         of the previous ones (Module 8)
#
# Important rule: to forecast 28 days ahead, the model can only use sales
# from at least 28 days before. So all sales features start at lag 28.

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DB_PATH = "data/m5.duckdb"
STORE = "CA_1"
CATEGORY = "FOODS"
HORIZON = 28        # days to forecast
N_FOLDS = 3         # test windows (same as 02_baselines.py)
TRAIN_DAYS = 730    # train on the last 2 years before each test window


# ---------------------------------------------------------------
# Step 1: load the sales of one store and one category
# ---------------------------------------------------------------
def load_sales():
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.sql(f"""
        SELECT item_id, date, weekday, units, sell_price, event_name_1, snap
        FROM clean.sales_daily
        WHERE store_id = '{STORE}' AND cat_id = '{CATEGORY}'
        ORDER BY item_id, date
    """).df()
    con.close()

    # No price = product not on sale yet, so these zeros are not real
    df.loc[df["sell_price"].isna(), "units"] = np.nan
    print(f"{STORE} {CATEGORY}: {df['item_id'].nunique()} products, {len(df):,} rows")
    return df


# ---------------------------------------------------------------
# Step 2: build the features (the information the model uses)
# ---------------------------------------------------------------
def add_features(df):
    sales = df.groupby("item_id")["units"]
    prices = df.groupby("item_id")["sell_price"]

    # Past sales (at least 28 days before)
    df["lag_28"] = sales.shift(28)    # same weekday, 4 weeks before
    df["lag_35"] = sales.shift(35)    # same weekday, 5 weeks before

    # Averages of the past sales, calculated inside each product
    # mean_7  = average of the 7 days that end 28 days before
    # mean_28 = average of the 28 days that end 28 days before
    lag_28 = df.groupby("item_id")["lag_28"]
    df["mean_7"] = lag_28.transform(lambda x: x.rolling(7).mean())
    df["mean_28"] = lag_28.transform(lambda x: x.rolling(28).mean())

    # Price: current price and change compared to 4 weeks before
    df["price_change"] = df["sell_price"] / prices.shift(28)

    # Calendar: event day, SNAP day and day of the week
    # (these are known in advance, so they can be used for the future)
    df["is_event"] = df["event_name_1"].notna().astype(int)
    df["snap"] = df["snap"].astype(int)
    weekdays = pd.get_dummies(df["weekday"], prefix="day", dtype=int)
    df = pd.concat([df, weekdays], axis=1)

    return df, list(weekdays.columns)


# ---------------------------------------------------------------
# Step 3: the models
# ---------------------------------------------------------------
# Ridge and Lasso need the features on the same scale (StandardScaler).
# Trees do not need scaling.
def make_models():
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.01)),
        "gradient_boosting": HistGradientBoostingRegressor(random_state=676),
    }


# Same error measures as 02_baselines.py
def errors(actual, forecast):
    diff = forecast - actual
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff ** 2))
    wape = 100 * np.sum(np.abs(diff)) / np.sum(actual)
    return mae, rmse, wape


# ---------------------------------------------------------------
# Step 4: backtest on the same 3 windows as the baselines
# ---------------------------------------------------------------
def backtest(df, features):
    dates = sorted(df["date"].unique())   # all the days, in order
    n_days = len(dates)
    rows = []
    last_ridge = None
    last_window = None   # forecasts of the last window (saved for step 04)

    for fold in range(N_FOLDS):
        test_start = dates[n_days - (N_FOLDS - fold) * HORIZON]
        test_end = dates[n_days - (N_FOLDS - fold) * HORIZON + HORIZON - 1]
        train_start = test_start - pd.Timedelta(days=TRAIN_DAYS)

        # Same products as the baselines: on sale in the last 28 days
        # before the window and in the whole window (56 days with sales data)
        check_start = test_start - pd.Timedelta(days=28)
        check = df[(df["date"] >= check_start) & (df["date"] <= test_end)]
        days_on_sale = check.groupby("item_id")["units"].count()
        keep = days_on_sale[days_on_sale == 56].index

        # Train: the 2 years before the window (only days on sale)
        train = df[(df["date"] >= train_start) & (df["date"] < test_start)]
        train = train[train["units"].notna()]

        # Test: the 28 days of the window, only the kept products
        test = df[(df["date"] >= test_start) & (df["date"] <= test_end)]
        test = test[test["item_id"].isin(keep)]

        # Missing features (product new in the store) are filled with 0
        X_train = train[features].fillna(0)
        X_test = test[features].fillna(0)

        # In the last window, keep the forecasts of each model
        is_last_fold = fold == N_FOLDS - 1
        if is_last_fold:
            last_window = test[["item_id", "date", "sell_price", "units"]].copy()

        for name, model in make_models().items():
            model.fit(X_train, train["units"])
            forecast = model.predict(X_test)
            forecast[forecast < 0] = 0   # sales cannot be negative

            mae, rmse, wape = errors(test["units"].to_numpy(), forecast)
            rows.append({
                "fold": fold + 1,
                "test_start": pd.Timestamp(test_start).date(),
                "products": len(keep),
                "method": name,
                "MAE": mae,
                "RMSE": rmse,
                "WAPE_pct": wape,
            })
            print(f"fold {fold + 1}: {name} done")

            if name == "ridge":
                last_ridge = model
            if is_last_fold:
                last_window[name] = forecast

    return pd.DataFrame(rows), last_ridge, last_window


# ---------------------------------------------------------------
# Step 5: what drives demand? (Ridge coefficients)
# ---------------------------------------------------------------
# The features were scaled, so the coefficients can be compared:
# a bigger number (positive or negative) means a stronger effect.
def ridge_coefficients(ridge, features):
    coefs = ridge.named_steps["ridge"].coef_   # the Ridge step of the pipeline
    table = pd.DataFrame({"feature": features, "coefficient": coefs})
    table["size"] = table["coefficient"].abs()
    return table.sort_values("size", ascending=False).drop(columns="size")


# ---------------------------------------------------------------
# Run, compare with the baselines and save
# ---------------------------------------------------------------
def main():
    df = load_sales()
    df, weekday_columns = add_features(df)
    features = ["lag_28", "lag_35", "mean_7", "mean_28", "sell_price",
                "price_change", "is_event", "snap"] + weekday_columns

    results, ridge, last_window = backtest(df, features)

    print("\n--- Error in each test window ---")
    print(results.round(3).to_string(index=False))

    # Put the baselines and the ML models in the same table
    baselines = pd.read_csv("exports/baseline_results.csv")
    everything = pd.concat([baselines, results])
    print("\n--- Average of the 3 windows: baselines vs ML (lower is better) ---")
    average = everything.groupby("method")[["MAE", "RMSE", "WAPE_pct"]].mean()
    print(average.sort_values("MAE").round(3))

    coefs = ridge_coefficients(ridge, features)
    print("\n--- What drives demand (Ridge, last window) ---")
    print(coefs.round(3).to_string(index=False))

    Path("exports").mkdir(exist_ok=True)
    results.to_csv("exports/ml_results.csv", index=False)
    coefs.to_csv("exports/ridge_coefficients.csv", index=False)
    last_window.to_csv("exports/forecasts_last_window.csv", index=False)
    print("\nSaved: exports/ml_results.csv, exports/ridge_coefficients.csv")
    print("       and exports/forecasts_last_window.csv")


if __name__ == "__main__":
    main()
