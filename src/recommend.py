from typing import Any

from pyspark.sql import DataFrame
from pyspark.sql import Window
from pyspark.sql import functions as F

from src.scoring import HybridScorer


class RecommendationService:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.scorer = HybridScorer(config)

    def build_recommendations(
        self,
        als_candidates: DataFrame,
        interactions: DataFrame,
        course_stats: DataFrame,
        users: DataFrame,
        items: DataFrame,
    ) -> DataFrame:
        candidates = (
            als_candidates
            .join(course_stats, on="item_idx", how="left")
            .join(users.select("user_idx", "user_id"), on="user_idx", how="left")
            .join(
                items.select(
                    F.col("item_idx"),
                    F.col("item_id").alias("item_id_from_items"),
                ),
                on="item_idx",
                how="left",
            )
        )

        candidates = candidates.withColumn(
            "item_id",
            F.coalesce(F.col("item_id"), F.col("item_id_from_items")),
        ).drop("item_id_from_items")

        if self.config["recommendation"].get("exclude_seen", True):
            seen_items = interactions.select("user_idx", "item_idx").dropDuplicates()

            candidates = (
                candidates
                .join(
                    seen_items.withColumn("already_seen", F.lit(True)),
                    on=["user_idx", "item_idx"],
                    how="left",
                )
                .where(F.col("already_seen").isNull())
                .drop("already_seen")
            )

        candidates = self._normalize_column(
            candidates,
            input_col="als_score",
            output_col="als_score_normalized",
        )

        scored = self.scorer.score(candidates)

        window = Window.partitionBy("user_idx").orderBy(F.desc("final_score"))

        top_k = int(self.config["recommendation"]["top_k"])

        return (
            scored
            .withColumn("rank", F.row_number().over(window))
            .where(F.col("rank") <= top_k)
            .withColumn("explanation", self._build_explanation())
            .select(
                "user_idx",
                "user_id",
                "item_idx",
                "item_id",
                "code_module",
                "code_presentation",
                "rank",
                "als_score",
                "als_score_normalized",
                "popularity_score",
                "bayesian_score",
                "module_affinity_score",
                "final_score",
                "explanation",
            )
        )

    @staticmethod
    def _build_explanation():
        return (
            F.when(
                F.col("als_score") >= 0.7,
                F.lit("Recommended because users with similar learning behavior interacted positively with this course."),
            )
            .when(
                F.col("bayesian_score") >= 0.6,
                F.lit("Recommended because this course has a stable historical success rate."),
            )
            .when(
                F.col("popularity_score") >= 0.6,
                F.lit("Recommended because this course is popular among students."),
            )
            .otherwise(
                F.lit("Recommended based on the combined hybrid relevance score."),
            )
        )

    @staticmethod
    def _normalize_column(df: DataFrame, input_col: str, output_col: str) -> DataFrame:
        stats = df.select(
            F.min(F.col(input_col)).alias("min_value"),
            F.max(F.col(input_col)).alias("max_value"),
        ).collect()[0]

        min_value = stats["min_value"]
        max_value = stats["max_value"]

        if min_value is None or max_value is None or max_value == min_value:
            return df.withColumn(output_col, F.lit(0.0))

        return df.withColumn(
            output_col,
            (F.col(input_col) - F.lit(min_value)) / (F.lit(max_value) - F.lit(min_value)),
        )
