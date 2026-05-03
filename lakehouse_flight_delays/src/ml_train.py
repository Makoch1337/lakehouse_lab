import mlflow
import polars as pl
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score
from config import GOLD_FEAT_TABLE

def train():
    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("flight_delays")

    df = pl.read_delta(GOLD_FEAT_TABLE).to_pandas()
    cat_cols = ["AIRLINE", "ORIGIN", "DEST", "season", "route"]
    for col in cat_cols:
        df[col] = df[col].astype("category").cat.codes

    X = df[["AIRLINE", "ORIGIN", "DEST", "hour", "day_of_week",
            "season", "route", "DISTANCE", "dep_delay_min"]]
    y_reg = df["arr_delay_min"]
    y_cls = df["is_delayed_15m"]

    X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    _, _, yc_train, yc_test = train_test_split(X, y_cls, test_size=0.2, random_state=42)

    # Регрессия
    with mlflow.start_run(run_name="regression"):
        rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_reg.fit(X_train, y_train)
        preds = rf_reg.predict(X_test)
        rmse = mean_squared_error(y_test, preds, squared=False)
        mlflow.log_params({"model_type": "random_forest_regression"})
        mlflow.log_metric("rmse", rmse)
        mlflow.sklearn.log_model(rf_reg, "model")
        mlflow.set_tag("gold_table_version", "latest")
        print(f"Regression RMSE: {rmse:.2f}")

    # Классификация
    with mlflow.start_run(run_name="classification"):
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train, yc_train)
        acc = accuracy_score(yc_test, clf.predict(X_test))
        mlflow.log_params({"model_type": "random_forest_classification"})
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(clf, "model")
        mlflow.set_tag("gold_table_version", "latest")
        print(f"Classification Accuracy: {acc:.4f}")

if __name__ == "__main__":
    train()