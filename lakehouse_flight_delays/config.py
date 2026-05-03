import os

STORAGE_BASE = os.getenv("STORAGE_BASE", "lakehouse")

BRONZE_TABLE = f"{STORAGE_BASE}/bronze/flights"
SILVER_TABLE = f"{STORAGE_BASE}/silver/flights_clean"
GOLD_AGG_TABLE = f"{STORAGE_BASE}/gold/agg_delays"
GOLD_FEAT_TABLE = f"{STORAGE_BASE}/gold/feature_table"

CSV_FILE = "data/flight_data_2018_2024.csv"
YEARS = range(2018, 2025)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "http://minio:9000")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "minioadmin")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin")