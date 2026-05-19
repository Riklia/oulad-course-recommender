import pytest
from pyspark.sql import functions as F

from src.models.als_recommender import ALSRecommender


@pytest.fixture
def als_config():
    return {
        "als": {
            "rank": 2,
            "max_iter": 2,
            "reg_param": 0.1,
            "implicit_prefs": True,
            "alpha": 1.0,
            "seed": 42,
        }
    }


def test_als_recommender_trains_and_generates_recommendations(spark, als_config):
    interactions = spark.createDataFrame(
        [
            (0, 0, 1.0),
            (0, 1, 0.8),
            (1, 1, 1.0),
            (1, 2, 0.7),
            (2, 0, 0.9),
            (2, 2, 1.0),
        ],
        ["user_idx", "item_idx", "interaction_score"],
    )

    recommender = ALSRecommender(als_config)
    recommender.train(interactions)

    recommendations = recommender.recommend_for_all_users(top_k=2)

    assert recommendations.count() > 0
    assert set(recommendations.columns) == {"user_idx", "item_idx", "als_score"}

    rows_per_user = (
        recommendations
        .groupBy("user_idx")
        .agg(F.count("*").alias("n_recommendations"))
        .collect()
    )

    assert all(row["n_recommendations"] <= 2 for row in rows_per_user)


def test_als_recommender_raises_before_training(spark, als_config):
    recommender = ALSRecommender(als_config)

    with pytest.raises(RuntimeError, match="not trained or loaded"):
        recommender.recommend_for_all_users(top_k=2)
