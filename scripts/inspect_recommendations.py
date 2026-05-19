"""
Inspect generated recommendations for quick sanity checks.

This utility script is not part of the main training pipeline. It is used during
development to verify that the recommendation table has a valid schema, contains
non-empty results, and has reasonable score distributions. It may be useful after
changing scoring weights, candidate generation logic, or the `exclude_seen` setting
in the configuration.

Inputs:
    data/processed/recommendations.parquet

Run:
    python scripts/inspect_recommendations.py
"""

from pathlib import Path

from src.load_config import load_config
from src.spark import get_spark


def main():
    config = load_config("configs/hybrid_default.yaml")
    processed_path = Path(config["data"]["processed_path"])

    spark = get_spark("InspectRecommendations")

    try:
        recommendations = spark.read.parquet(
            str(processed_path / "recommendations.parquet")
        )

        print("Schema:")
        recommendations.printSchema()

        print("Total rows:", recommendations.count())
        print("Distinct users:", recommendations.select("user_idx").distinct().count())
        print("Distinct recommended items:", recommendations.select("item_idx").distinct().count())

        print("Sample recommendations:")
        recommendations.orderBy("user_idx", "rank").show(50, truncate=False)

        print("Score distribution:")
        recommendations.select(
            "als_score",
            "popularity_score",
            "bayesian_score",
            "module_affinity_score",
            "final_score",
        ).summary().show(truncate=False)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
