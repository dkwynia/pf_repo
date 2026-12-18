import warnings
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")  # quiets statsmodels convergence messages

# ---- Configuration ----------------------------------------------------------
CONN_URL = (r"mssql+pyodbc://@ASUSCUBE-202407\ASUSCUBESQL/wynia?driver=ODBC+Driver+18+for+SQL+Server"
            "&trusted_connection=yes&TrustServerCertificate=yes")
SOURCE_TABLE = "dbo.F_QUICKEN_DATA"
SPENDING_TYPES = ["Bank", "Cash", "CCard"]
TOP_N_CATEGORIES = 10
HORIZON = 12              # months to forecast
BACKTEST_MONTHS = 12      # months held out for testing
MIN_CAT_MONTHS = 24       # minimum non-zero months before forecasting a category

engine = create_engine(CONN_URL)

# ---- 1. Load and clean -------------------------------------------------------
raw = pd.read_sql(f"""
    SELECT QDATA_SK, ROW_DATE, PAYEE, TRANSACTION_AMOUNT, CATEGORY, TAG,
           ACCOUNT, ACCOUNT_TYPE, SOURCE_FILE_NAME
    FROM {SOURCE_TABLE} 
    WHERE ROW_DATE > '2021-01-01'      
""", engine)

df = raw.copy()
df["ROW_DATE"] = pd.to_datetime(df["ROW_DATE"])
df["PAYEE"] = df["PAYEE"].fillna("").str.strip()
df["CATEGORY"] = df["CATEGORY"].str.strip()

# Same date, payee, amount, and account can be a real repeat purchase.
# Check the count before trusting this drop.
dupes = df.duplicated(subset=["ROW_DATE", "PAYEE", "TRANSACTION_AMOUNT", "ACCOUNT"], keep="first")
print(f"Dropping {dupes.sum()} likely duplicate rows")
df = df[~dupes]

# ---- 2. Keep only spending ----------------------------------------------------
spend = df[df["ACCOUNT_TYPE"].isin(SPENDING_TYPES)].copy()

# Quicken-style transfers have a category like "[Chase Card]"; drop them
is_transfer = spend["CATEGORY"].fillna("").str.startswith("[")
spend = spend[~is_transfer]

# Bank: keep outflows only (paychecks and other income are positive).
# Card and cash: net everything, so refunds reduce spending.
keep = spend["ACCOUNT_TYPE"].isin(["CCard", "Cash"]) | (spend["TRANSACTION_AMOUNT"] < 0)
spend = spend[keep].copy()
spend["Spend"] = -spend["TRANSACTION_AMOUNT"]

# ---- 3. Categorize uncategorized rows ----------------------------------------
spend["CATEGORY"] = spend["CATEGORY"].fillna("")
spend["CATEGORY_SOURCE"] = "labeled"

labeled = spend[spend["CATEGORY"] != ""]
unlabeled = spend[spend["CATEGORY"] == ""]

if len(unlabeled) and labeled["CATEGORY"].nunique() > 1:
    X_tr, X_te, y_tr, y_te = train_test_split(
        labeled["PAYEE"], labeled["CATEGORY"], test_size=0.2, random_state=0)
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                        LogisticRegression(max_iter=1000))
    clf.fit(X_tr, y_tr)
    print("Category holdout accuracy:", round(clf.score(X_te, y_te), 3))

    clf.fit(labeled["PAYEE"], labeled["CATEGORY"])
    spend.loc[unlabeled.index, "CATEGORY"] = pd.Series(
        clf.predict(unlabeled["PAYEE"]), index=unlabeled.index)
    spend.loc[unlabeled.index, "CATEGORY_SOURCE"] = "predicted"
    print(f"Predicted categories for {len(unlabeled)} rows")

# ---- 4. Monthly summaries ----------------------------------------------------
# Drop the current month: it's incomplete and would look like a drop in spending.
this_month = pd.Timestamp.today().normalize().replace(day=1)

monthly_total = spend.set_index("ROW_DATE").resample("MS")["Spend"].sum()
monthly_total = monthly_total[monthly_total.index < this_month]

monthly_cat = (spend.groupby([pd.Grouper(key="ROW_DATE", freq="MS"), "CATEGORY"])["Spend"]
                    .sum().unstack(fill_value=0))
monthly_cat = monthly_cat[monthly_cat.index < this_month]

# ---- 5. Forecasting ----------------------------------------------------------
def fit_ets(series, horizon):
    """Damped-trend, additive-seasonal exponential smoothing."""
    s = series.asfreq("MS")
    model = ExponentialSmoothing(
        s, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12,
        initialization_method="estimated").fit()
    return model.forecast(horizon)

def backtest(series, test_months):
    train, test = series.iloc[:-test_months], series.iloc[-test_months:]
    ets_pred = fit_ets(train, test_months).values
    naive_pred = series.shift(12).iloc[-test_months:].values  # same month last year
    actual = test.values
    return {
        "ETS MAE": float(np.mean(np.abs(actual - ets_pred))),
        "Seasonal naive MAE": float(np.mean(np.abs(actual - naive_pred))),
    }

bt = backtest(monthly_total, BACKTEST_MONTHS)
print("Backtest on last", BACKTEST_MONTHS, "months:", {k: round(v, 2) for k, v in bt.items()})

# Total forecast: use whichever model did better in the backtest
if bt["ETS MAE"] <= bt["Seasonal naive MAE"]:
    total_fc = fit_ets(monthly_total, HORIZON)
    total_model = "ETS"
else:
    future_idx = pd.date_range(monthly_total.index[-1] + pd.DateOffset(months=1),
                               periods=HORIZON, freq="MS")
    total_fc = pd.Series(monthly_total.iloc[-12:].values[:HORIZON], index=future_idx)
    total_model = "Seasonal naive"
total_fc = total_fc.clip(lower=0)
print("Total forecast model:", total_model)

# Per-category forecasts for the largest categories with enough history
top_cats = monthly_cat.sum().nlargest(TOP_N_CATEGORIES).index
cat_frames = []
for cat in top_cats:
    s = monthly_cat[cat]
    if (s > 0).sum() < MIN_CAT_MONTHS:
        print(f"Skipping {cat}: not enough history")
        continue
    f = fit_ets(s, HORIZON).clip(lower=0)
    cat_frames.append(pd.DataFrame({"Category": cat, "Month": f.index,
                                    "Forecast": f.values, "Model": "ETS"}))

total_frame = pd.DataFrame({"Category": "(Total)", "Month": total_fc.index,
                            "Forecast": total_fc.values, "Model": total_model})
forecast_out = pd.concat([total_frame] + cat_frames, ignore_index=True)

# ---- 6. Write results back to SQL Server --------------------------------------
actuals_out = (monthly_cat.stack().rename("Actual").reset_index()
               .rename(columns={"ROW_DATE": "Month", "CATEGORY": "Category"}))

# if_exists="replace" drops and recreates these tables each run
forecast_out.to_sql("SpendForecast", engine, schema="dbo", if_exists="replace", index=False)
actuals_out.to_sql("SpendMonthly", engine, schema="dbo", if_exists="replace", index=False)

print("Wrote dbo.SpendForecast and dbo.SpendMonthly")