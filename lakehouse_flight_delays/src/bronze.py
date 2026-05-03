import polars as pl
from deltalake import write_deltalake
from config import CSV_FILE, BRONZE_TABLE, YEARS

def load_by_year():
    lazy_df = pl.scan_csv(CSV_FILE, try_parse_dates=True)
    df_all = lazy_df.collect()

    df_all = df_all.rename({col: col.strip().strip('"') for col in df_all.columns})

    empty_cols = [c for c in df_all.columns if c == ""]
    if empty_cols:
        df_all = df_all.drop(empty_cols)

    for year in sorted(df_all["Year"].unique().to_list()):
        if year not in YEARS:
            continue
        batch = df_all.filter(pl.col("Year") == year)
        write_deltalake(BRONZE_TABLE, batch, mode="append")
        print(f"Загружен {year} год: {batch.height} записей")

if __name__ == "__main__":
    load_by_year()