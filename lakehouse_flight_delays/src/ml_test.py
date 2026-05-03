import mlflow
import polars as pl
import joblib
import tempfile
import os
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score
from config import GOLD_FEAT_TABLE

def train():
    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("flight_delays")

    df = pl.read_delta(GOLD_FEAT_TABLE).to_pandas()
    df = df.sample(n=2000, random_state=42)

    cat_cols = ["AIRLINE", "ORIGIN", "DEST", "season", "route"]
    for col in cat_cols:
        df[col] = df[col].astype("category").cat.codes

    X = df[["AIRLINE", "ORIGIN", "DEST", "hour", "day_of_week",
            "season", "route", "DISTANCE", "dep_delay_min"]]
    y_reg = df["arr_delay_min"]
    y_cls = df["is_delayed_15m"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )
    _, _, yc_train, yc_test = train_test_split(
        X, y_cls, test_size=0.2, random_state=42
    )

    # Регрессия
    with mlflow.start_run(run_name="regression"):
        rf_reg = RandomForestRegressor(n_estimators=5, max_depth=5, random_state=42)
        rf_reg.fit(X_train, y_train)
        preds = rf_reg.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        rmse = mse ** 0.5
        print(f"Regression RMSE: {rmse:.2f}")

        mlflow.log_params({"model_type": "random_forest_regression", "n_estimators": 5})
        mlflow.log_metric("rmse", rmse)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            joblib.dump(rf_reg, tmp.name)
            mlflow.log_artifact(tmp.name, artifact_path="model")
            os.unlink(tmp.name)

        mlflow.set_tag("gold_table_version", "latest")

    # Классификация
    with mlflow.start_run(run_name="classification"):
        clf = RandomForestClassifier(n_estimators=5, max_depth=5, random_state=42)
        clf.fit(X_train, yc_train)
        acc = accuracy_score(yc_test, clf.predict(X_test))
        print(f"Classification Accuracy: {acc:.4f}")

        mlflow.log_params({"model_type": "random_forest_classification", "n_estimators": 5})
        mlflow.log_metric("accuracy", acc)

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
            joblib.dump(clf, tmp.name)
            mlflow.log_artifact(tmp.name, artifact_path="model")
            os.unlink(tmp.name)

        mlflow.set_tag("gold_table_version", "latest")

if __name__ == "__main__":
    train()