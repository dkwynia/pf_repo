import warnings
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

# ---- Configuration ----------------------------------------------------------
CONN_URL = (r"mssql+pyodbc://@ASUSCUBE-202407\ASUSCUBESQL/wynia?driver=ODBC+Driver+18+for+SQL+Server"
            "&trusted_connection=yes&TrustServerCertificate=yes")
SOURCE_TABLE = "dbo.F_QUICKEN_DATA"
MAPPING_FILE = "category_groups.txt"           # your CATEGORY -> CATEGORY_GROUP list
SPENDING_TYPES = ["Bank", "Cash", "CCard"]
PLAN_LEVEL = "CATEGORY_GROUP"                  # use "CATEGORY" for the detailed view
# Groups that aren't spending for planning purposes. Edit to taste.
EXCLUDE_PREFIXES = ("INVESTING", "Payroll Taxes", "Payroll Insurance", "HSA -",
                    "Becky's Income", "David's Income", "Imputed Income", "Other Income")
TOP_N_GROUPS = 300
HORIZON = 12
BACKTEST_MONTHS = 12
MIN_GROUP_MONTHS = 24

engine = create_engine(CONN_URL)

# ---- 1. Load mapping from the database and transactions ----------------------
MAPPING_TABLE = "dbo.D_CATEGORY_TO_GROUPS"

mapping = pd.read_sql(f"""
    SELECT CATEGORY, CATEGORY_GROUP
    FROM {MAPPING_TABLE}
""", engine)
mapping["CATEGORY"] = mapping["CATEGORY"].str.strip()
mapping["CATEGORY_GROUP"] = mapping["CATEGORY_GROUP"].fillna("Unassigned")
mapping = mapping.drop_duplicates("CATEGORY")

raw = pd.read_sql(f"""
    SELECT QDATA_SK, ROW_DATE, PAYEE, TRANSACTION_AMOUNT, CATEGORY, TAG,
           ACCOUNT, ACCOUNT_TYPE, SOURCE_FILE_NAME
    FROM {SOURCE_TABLE} where ROW_DATE > '2021-01-01'
""", engine)

df = raw.copy()
df["ROW_DATE"] = pd.to_datetime(df["ROW_DATE"])
df["PAYEE"] = df["PAYEE"].fillna("").str.strip()
df["CATEGORY"] = df["CATEGORY"].str.strip()

# Same date, payee, amount, and account can be a real repeat purchase.
dupes = df.duplicated(subset=["ROW_DATE", "PAYEE", "TRANSACTION_AMOUNT", "ACCOUNT"], keep="first")
print(f"Dropping {dupes.sum()} likely duplicate rows")
df = df[~dupes]

# ---- 2. Keep only spending ----------------------------------------------------
spend = df[df["ACCOUNT_TYPE"].isin(SPENDING_TYPES)].copy()
is_transfer = spend["CATEGORY"].fillna("").str.startswith("[")
spend = spend[~is_transfer]

# Bank: outflows only (paychecks are positive). Card and cash: net everything.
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
    spend.loc[unlabeled.index, "CATEGORY"] = clf.predict(unlabeled["PAYEE"])
    spend.loc[unlabeled.index, "CATEGORY_SOURCE"] = "predicted"
    print(f"Predicted categories for {len(unlabeled)} rows")

# ---- 4. Attach groups and drop non-spending groups ----------------------------
spend = spend.merge(mapping, on="CATEGORY", how="left")
spend["CATEGORY_GROUP"] = spend["CATEGORY_GROUP"].fillna("Unmapped")
print("Unmapped categories:", sorted(spend.loc[spend["CATEGORY_GROUP"] == "Unmapped", "CATEGORY"].unique()))

spend = spend[~spend["CATEGORY_GROUP"].map(lambda g: g.startswith(EXCLUDE_PREFIXES))]

# ---- 5. Monthly series (drop the incomplete current month) ----------------------
this_month = pd.Timestamp.today().normalize().replace(day=1)

monthly_total = spend.set_index("ROW_DATE").resample("MS")["Spend"].sum()
monthly_total = monthly_total[monthly_total.index < this_month]

monthly_plan = (spend.groupby([pd.Grouper(key="ROW_DATE", freq="MS"), PLAN_LEVEL])["Spend"]
                     .sum().unstack(fill_value=0))
monthly_plan = monthly_plan[monthly_plan.index < this_month]

# ---- 6. Forecasting -----------------------------------------------------------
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
print("Total backtest:", {k: round(v, 2) for k, v in bt.items()})

if bt["ETS MAE"] <= bt["Seasonal naive MAE"]:
    total_fc, total_model = fit_ets(monthly_total, HORIZON), "ETS"
else:
    future_idx = pd.date_range(monthly_total.index[-1] + pd.DateOffset(months=1),
                               periods=HORIZON, freq="MS")
    total_fc = pd.Series(monthly_total.iloc[-12:].values[:HORIZON], index=future_idx)
    total_model = "Seasonal naive"
total_fc = total_fc.clip(lower=0)

# Per-group forecasts for the largest groups with enough history
top_groups = monthly_plan.sum().nlargest(TOP_N_GROUPS).index
plan_frames = []
for name in top_groups:
    s = monthly_plan[name]
    if (s > 0).sum() < MIN_GROUP_MONTHS:
        print(f"Skipping {name}: not enough history")
        continue
    f = fit_ets(s, HORIZON).clip(lower=0)
    plan_frames.append(pd.DataFrame({"PlanItem": name, "Month": f.index,
                                     "Forecast": f.values, "Model": "ETS"}))

total_frame = pd.DataFrame({"PlanItem": "(Total)", "Month": total_fc.index,
                            "Forecast": total_fc.values, "Model": total_model})
forecast_out = pd.concat([total_frame] + plan_frames, ignore_index=True)

# ---- 7. Write results back to SQL Server ----------------------------------------
actuals_out = (monthly_plan.stack().rename("Actual").reset_index()
               .rename(columns={"ROW_DATE": "Month", PLAN_LEVEL: "PlanItem"}))

forecast_out.to_sql("SpendForecast", engine, schema="dbo", if_exists="replace", index=False)
actuals_out.to_sql("SpendMonthly", engine, schema="dbo", if_exists="replace", index=False)
print("Wrote dbo.SpendForecast and dbo.SpendMonthly")