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
    pass

def summarize_matches(df: pd.DataFrame) -> None:
    pass

