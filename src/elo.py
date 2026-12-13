import pandas as pd

def expected_score(rating_a: float, rating_b: float) -> float:
    """
    Calculate Player A's expected probability of winning
    using the Elo rating formula.
    """
    prob_a = 1 / (1 + 10 ** ((rating_b - rating_a)/400))
    return prob_a

def update_elo(
    rating_a: float,
    rating_b: float,
    score_a: int,
    k: float = 32
) -> tuple[float, float]:
    """
    Update both players' Elo ratings after a match.

    score_a:
        1 = Player A wins
        0 = Player B wins

    Returns:
        (new_rating_a, new_rating_b)
    """
    prob_a = expected_score(rating_a, rating_b)
    r_a_new = rating_a + k * (score_a - prob_a)

    score_b = 1 - score_a
    prob_b = 1 - prob_a
    r_b_new = rating_b + k * (score_b - prob_b)

    return (r_a_new, r_b_new)

def calculate_elo_features(df: pd.DataFrame, k: float = 32) -> pd.DataFrame:
    """
    Calculate pre-match Elo features using historical ATP results.

    Every player starts at 1500 Elo.
    """
    elo_ratings = {}
    initial_rating = 1500.0
    new_df = df.copy(deep=True)

    new_df["winner_elo_initial"] = initial_rating
    new_df["loser_elo_initial"] = initial_rating
    for date, tournament_matches in new_df.groupby(
            "tourney_date", sort=True):
        for index, row in tournament_matches.iterrows():
            winner_id = row["winner_id"]
            loser_id = row["loser_id"]
            winner_elo = elo_ratings.get(winner_id, initial_rating)
            loser_elo = elo_ratings.get(loser_id, initial_rating)
            new_df.at[index, "winner_elo_initial"] = winner_elo
            new_df.at[index, "loser_elo_initial"] = loser_elo

        for index, row in tournament_matches.iterrows():
            winner_id = row["winner_id"]
            loser_id = row["loser_id"]

            winner_elo = elo_ratings.get(winner_id, initial_rating)
            loser_elo = elo_ratings.get(loser_id, initial_rating)

            new_winner_elo, new_loser_elo = update_elo(
                winner_elo,
                loser_elo,
                1,
                k
            )
            elo_ratings[winner_id] = new_winner_elo
            elo_ratings[loser_id] = new_loser_elo
    return new_df



if __name__ == "__main__":
    print(update_elo(1500, 1500, 1))
    print(update_elo(1500, 1500, 0))
    print(update_elo(1600, 1500, 1))
    print(update_elo(1600, 1500, 0))