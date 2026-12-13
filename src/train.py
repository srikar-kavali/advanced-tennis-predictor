import pandas as pd

def split_date(df: pd.DataFrame):
    years = df["tourney_data"].dt.year

    train_df = df[years <= 2022].copy()
    val_df = df[years == 2023].copy()
    test_df = df[years == 2024].copy()

    return train_df, val_df, test_df