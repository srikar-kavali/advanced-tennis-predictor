from pathlib import Path
import pandas as pd
from PIL.ImagePalette import raw


def load_matches(data_dir: str, start_year: int, end_year: int) -> pd.DataFrame:
    data_path = Path(data_dir)
    dfs = [
        pd.read_csv(data_path / f"atp_matches_{year}.csv")
        for year in range(start_year, end_year + 1)
        if (data_path / f"atp_matches_{year}.csv").exists()
    ]
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def clean_matches(df: pd.DataFrame) -> pd.DataFrame:
    clean_df = df.copy()

    clean_df["tourney_date"] = pd.to_datetime(
        clean_df["tourney_date"].astype(str),
        format="%Y%m%d"
    )

    clean_df = clean_df.drop_duplicates()
    clean_df = clean_df.dropna(subset=["winner_id", "loser_id"])
    clean_df = clean_df.sort_values(by="tourney_date")

    return clean_df

def summarize_matches(df: pd.DataFrame) -> None:
    total_matches = len(df)
    print(f"Total matches: {total_matches}")
    num_columns = df.shape[1]
    print(f"Number of columns: {num_columns}")
    earliest_date = df["tourney_date"].min()
    print(f"Earliest date: {earliest_date}")
    latest_date = df["tourney_date"].max()
    print(f"Latest tournament date: {latest_date}")
    matches_per_year = df["tourney_date"].dt.year.value_counts().sort_index()
    print(f"Number of matches per year: {matches_per_year}")
    matches_per_surface = df["surface"].value_counts(dropna=False)
    print(f"Number of matches per surface: {matches_per_surface}")
    missing = df.isna().sum().sort_values(ascending=False).head(10)
    print(f"Top 10 columns with missing values:\n{missing}")

if __name__ == "__main__":
    df = load_matches("data/raw", 2015, 2024)
    df = clean_matches(df)
    summarize_matches(df)