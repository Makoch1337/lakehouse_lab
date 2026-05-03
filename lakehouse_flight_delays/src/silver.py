import polars as pl
from deltalake import DeltaTable, write_deltalake
from config import BRONZE_TABLE, SILVER_TABLE

def build_silver():
    bronze = pl.scan_delta(BRONZE_TABLE)

    silver = (
        bronze
        .filter(
            (pl.col("Cancelled") == 0) &
            pl.col("ArrDelayMinutes").is_not_null() &
            pl.col("DepDelayMinutes").is_not_null()
        )
        .select([
            pl.col("FlightDate"),
            pl.col("Operating_Airline").alias("AIRLINE"),
            pl.col("Origin").alias("ORIGIN"),
            pl.col("Dest").alias("DEST"),
            pl.col("DepDelayMinutes").alias("DEP_DELAY"),
            pl.col("ArrDelayMinutes").alias("ARR_DELAY"),
            pl.col("Distance").alias("DISTANCE"),
            pl.col("DayOfWeek").alias("day_of_week"),
            pl.col("Month").alias("month"),
            pl.col("Year").alias("year"),
            (pl.col("CRSDepTime") // 100).alias("hour"),
        ])
        .with_columns([
            pl.when(pl.col("month").is_in([12, 1, 2]))
              .then(pl.lit("winter"))
              .when(pl.col("month").is_in([3, 4, 5]))
              .then(pl.lit("spring"))
              .when(pl.col("month").is_in([6, 7, 8]))
              .then(pl.lit("summer"))
              .otherwise(pl.lit("fall"))
              .alias("season"),
            (pl.col("ORIGIN") + "_" + pl.col("DEST")).alias("route"),
        ])
        .collect()
    )

    if DeltaTable.is_deltatable(SILVER_TABLE):
        dt = DeltaTable(SILVER_TABLE)
        (
            dt.merge(
                source=pl.DataFrame(silver),
                predicate="target.ORIGIN = source.ORIGIN AND target.DEST = source.DEST "
                          "AND target.FlightDate = source.FlightDate",
                source_alias="source",
                target_alias="target",
            )
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute()
        )
    else:
        write_deltalake(SILVER_TABLE, silver, partition_by=["year", "month"])

if __name__ == "__main__":
    build_silver()