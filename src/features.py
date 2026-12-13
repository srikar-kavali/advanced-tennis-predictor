import pandas as pd
import numpy as np

def create_match_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert ATP winner/loser records into neutral
    Player A / Player B training examples.

    Target:
        1 = Player A wins
        0 = Player B wins
    """
    # Player Rank
    features_df = df.copy()
    winner_is_a = features_df["winner_id"] < features_df["loser_id"]
    features_df["player_a_rank"] = np.where(
        winner_is_a,
        features_df["winner_rank"],
        features_df["loser_rank"]
    )
    features_df["player_b_rank"] = np.where(
        winner_is_a,
        features_df["loser_rank"],
        features_df["winner_rank"]
    )
    features_df["target"] = np.where(winner_is_a, 1, 0)
    features_df["rank_difference"] = (
            features_df["player_b_rank"] - features_df["player_a_rank"])

    #Player Age
    features_df["player_a_age"] = np.where(
        winner_is_a,
        features_df["winner_age"],
        features_df["loser_age"],
    )
    features_df["player_b_age"] = np.where(
        winner_is_a,
        features_df["loser_age"],
        features_df["winner_age"],
    )
    features_df["age_difference"] = (
        features_df["player_a_age"] - features_df["player_b_age"]
    )

    # Player ATP ranking points
    features_df["player_a_rank_points"] = np.where(
        winner_is_a,
        features_df["winner_rank_points"],
        features_df["loser_rank_points"]
    )

    features_df["player_b_rank_points"] = np.where(
        winner_is_a,
        features_df["loser_rank_points"],
        features_df["winner_rank_points"]
    )

    features_df["rank_points_difference"] = (
        features_df["player_a_rank_points"] - features_df["player_b_rank_points"]
    )

    # ELO
    features_df["player_a_elo"] = np.where(
        winner_is_a,
        features_df["winner_elo_initial"],
        features_df["loser_elo_initial"]
    )

    features_df["player_b_elo"] = np.where(
        winner_is_a,
        features_df["loser_elo_initial"],
        features_df["winner_elo_initial"]
    )

    features_df["elo_difference"] = (
            features_df["player_a_elo"] - features_df["player_b_elo"]
    )
    return features_df


