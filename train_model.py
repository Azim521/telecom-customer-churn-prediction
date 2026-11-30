"""Train the Logistic Regression pipeline used in the CSD302 notebook."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import make_scorer, f1_score

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "telecom_churn_logistic_model.joblib"

def load_clean_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype("string").str.strip(), errors="coerce")
    blank = df["TotalCharges"].isna()
    # Notebook validation: these blank records have tenure=0 and Churn=No.
    df.loc[blank, "TotalCharges"] = 0
    return df

def train():
    df = load_clean_data()
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    numeric = X_train.select_dtypes(include=["int64", "float64", "Float64"]).columns.tolist()
    categorical = X_train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    churn_f1 = make_scorer(f1_score, pos_label="Yes", zero_division=0)
    search = GridSearchCV(
        pipeline, {"classifier__C": [0.01, 0.1, 1, 10, 100]},
        scoring=churn_f1, cv=cv, n_jobs=-1, refit=True,
    )
    search.fit(X_train, y_train)
    joblib.dump(search.best_estimator_, MODEL_PATH)
    print(f"Saved: {MODEL_PATH}")
    print("Best parameters:", search.best_params_)
    print("Best CV churn F1:", round(search.best_score_, 4))
    return search.best_estimator_

if __name__ == "__main__":
    train()
