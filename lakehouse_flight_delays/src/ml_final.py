import mlflow
import polars as pl
import joblib
import tempfile, os
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score
from config import GOLD_FEAT_TABLE

def log_model(model, name):
    """Сохранить модель как артефакт."""
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
        joblib.dump(model, tmp.name)
        mlflow.log_artifact(tmp.name, artifact_path=f"model_{name}")
        os.unlink(tmp.name)

def train():
    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("flight_delays")

    df = pl.read_delta(GOLD_FEAT_TABLE).to_pandas()
    df = df.sample(n=10000, random_state=42) 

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

    models_reg = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=20, max_depth=10, random_state=42, n_jobs=-1)
    }
    best_rmse = float("inf")
    best_reg_name = None
    with mlflow.start_run(run_name="regression_comparison"):
        for name, model in models_reg.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            print(f"{name} RMSE: {rmse:.2f}")
            mlflow.log_metric(f"rmse_{name}", rmse)
            log_model(model, name)
            if rmse < best_rmse:
                best_rmse = rmse
                best_reg_name = name
        if "RandomForestRegressor" in models_reg:
            rf = models_reg["RandomForestRegressor"]
            importances = rf.feature_importances_
            feat_names = X.columns
            imp_str = "; ".join([f"{feat}: {imp:.4f}" for feat, imp in zip(feat_names, importances)])
            print("Feature importance (RandomForest):", imp_str)
            mlflow.set_tag("feature_importance", imp_str[:500])
        mlflow.log_metric("best_rmse", best_rmse)
        mlflow.set_tag("best_reg_model", best_reg_name)
        mlflow.set_tag("gold_table_version", "latest")

    models_cls = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=20, max_depth=10, random_state=42, n_jobs=-1)
    }
    best_acc = 0
    best_cls_name = None
    with mlflow.start_run(run_name="classification_comparison"):
        for name, model in models_cls.items():
            model.fit(X_train, yc_train)
            preds = model.predict(X_test)
            acc = accuracy_score(yc_test, preds)
            print(f"{name} Accuracy: {acc:.4f}")
            mlflow.log_metric(f"accuracy_{name}", acc)
            log_model(model, name)
            if acc > best_acc:
                best_acc = acc
                best_cls_name = name
        if "RandomForestClassifier" in models_cls:
            rf = models_cls["RandomForestClassifier"]
            importances = rf.feature_importances_
            feat_names = X.columns
            imp_str = "; ".join([f"{feat}: {imp:.4f}" for feat, imp in zip(feat_names, importances)])
            print("Feature importance (RandomForest):", imp_str)
            mlflow.set_tag("feature_importance", imp_str[:500])
        mlflow.log_metric("best_accuracy", best_acc)
        mlflow.set_tag("best_cls_model", best_cls_name)
        mlflow.set_tag("gold_table_version", "latest")

if __name__ == "__main__":
    train()