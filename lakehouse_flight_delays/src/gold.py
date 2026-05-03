# src/gold.py
import polars as pl
from deltalake import write_deltalake
from config import SILVER_TABLE, GOLD_AGG_TABLE, GOLD_FEAT_TABLE

def build_gold():
    silver = pl.scan_delta(SILVER_TABLE)

    # Аналитические агрегаты
    agg = (
        silver
        .group_by(["AIRLINE", "ORIGIN", "hour", "season"])
        .agg([
            pl.col("ARR_DELAY").mean().alias("avg_arr_delay"),
            pl.col("DEP_DELAY").mean().alias("avg_dep_delay"),
            pl.col("ARR_DELAY").std().alias("std_arr_delay"),
            pl.len().alias("num_flights"),
        ])
        .collect()
    )
    write_deltalake(GOLD_AGG_TABLE, agg, mode="overwrite")

    # Фичерная таблица
    feat = (
        silver
        .select([
            "AIRLINE", "ORIGIN", "DEST", "hour", "day_of_week",
            "season", "route", "DISTANCE",
            pl.col("DEP_DELAY").alias("dep_delay_min"),
            pl.col("ARR_DELAY").alias("arr_delay_min"),
            (pl.col("ARR_DELAY") > 15).cast(pl.Int8).alias("is_delayed_15m"),
            (pl.col("ARR_DELAY") > 30).cast(pl.Int8).alias("is_delayed_30m"),
        ])
        .collect()
    )
    write_deltalake(GOLD_FEAT_TABLE, feat, mode="overwrite")

if __name__ == "__main__":
    build_gold()