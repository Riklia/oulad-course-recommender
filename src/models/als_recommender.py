from pathlib import Path
from typing import Any

from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class ALSRecommender:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.model: ALSModel | None = None

    def train(self, interactions: DataFrame) -> ALSModel:
        als_config = self.config["als"]

        training_data = interactions.select(
            F.col("user_idx").cast("int"),
            F.col("item_idx").cast("int"),
            F.col("interaction_score").cast("float"),
        ).where(F.col("interaction_score") > 0)

        als = ALS(
            userCol="user_idx",
            itemCol="item_idx",
            ratingCol="interaction_score",
            rank=int(als_config["rank"]),
            maxIter=int(als_config["max_iter"]),
            regParam=float(als_config["reg_param"]),
            implicitPrefs=bool(als_config["implicit_prefs"]),
            alpha=float(als_config["alpha"]),
            coldStartStrategy="drop",
            seed=int(als_config["seed"]),
        )

        self.model = als.fit(training_data)
        return self.model

    def recommend_for_all_users(self, top_k: int) -> DataFrame:
        if self.model is None:
            raise RuntimeError("ALS model is not trained or loaded.")

        return (
            self.model
            .recommendForAllUsers(top_k)
            .select(
                "user_idx",
                F.explode("recommendations").alias("recommendation"),
            )
            .select(
                "user_idx",
                F.col("recommendation.item_idx").alias("item_idx"),
                F.col("recommendation.rating").alias("als_score"),
            )
        )

    def transform(self, user_item_pairs: DataFrame) -> DataFrame:
        if self.model is None:
            raise RuntimeError("ALS model is not trained or loaded.")

        return (
            self.model
            .transform(user_item_pairs)
            .withColumnRenamed("prediction", "als_score")
        )

    def save(self, path: str | Path) -> None:
        if self.model is None:
            raise RuntimeError("ALS model is not trained or loaded.")

        self.model.write().overwrite().save(str(path))

    def load(self, path: str | Path) -> ALSModel:
        self.model = ALSModel.load(str(path))
        return self.model
    