import pandas as pd
from sqlalchemy import create_engine

engine = create_engine(
    r"mssql+pyodbc://@ASUSCUBE-202407\ASUSCUBESQL/wynia?driver=ODBC+Driver+18+for+SQL+Server"
    "&trusted_connection=yes&TrustServerCertificate=yes"
)
df = pd.read_sql("SELECT QDATA_SK,ROW_DATE,PAYEE,TRANSACTION_AMOUNT,CATEGORY,TAG,ACCOUNT,ACCOUNT_TYPE,SOURCE_FILE_NAME from F_QUICKEN_DATA where row_date > '2021-01-01'and CATEGORY not like '%[%' and CATEGORY not like '%]%'", engine)
df["ROW_DATE"] = pd.to_datetime(df["ROW_DATE"])

spend = df[df["TRANSACTION_AMOUNT"] < 0]

monthly = spend.set_index("ROW_DATE").resample("MS")["TRANSACTION_AMOUNT"].sum()

by_category = (
    spend.groupby([pd.Grouper(key="ROW_DATE", freq="MS"), "CATEGORY"])["TRANSACTION_AMOUNT"]
         .sum()
         .unstack(fill_value=0)
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split

labeled = df[df["CATEGORY"].notna() & df["PAYEE"].notna()]
X_tr, X_te, y_tr, y_te = train_test_split(
    labeled["PAYEE"], labeled["CATEGORY"], test_size=0.2, random_state=0
)

clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2),
                    LogisticRegression(max_iter=1000))
clf.fit(X_tr, y_tr)
print("Holdout accuracy:", clf.score(X_te, y_te))

spending_types = ["Bank", "Cash", "CCard"]
spend_df = df[df["ACCOUNT_TYPE"].isin(spending_types)]
spend = spend_df[spend_df["TRANSACTION_AMOUNT"] < 0].assign(
    Spend=lambda d: -d["TRANSACTION_AMOUNT"]
)

print(df["CATEGORY"].str.startswith("[", na=False).sum(), "transfer-like rows")