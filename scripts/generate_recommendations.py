import argparse
from pathlib import Path
from typing import Any

from src.load_config import load_config
from src.models.als_recommender import ALSRecommender
from src.recommend import RecommendationService
from src.spark import get_spark


def generate_recommendations(config: dict[str, Any]) -> None:
    processed_path = Path(config["data"]["processed_path"])
    model_path = Path("artifacts") / "als_model"
    output_path = processed_path / "recommendations.parquet"

    spark = get_spark("OULAD recommendation generation")

    try:
        interactions = spark.read.parquet(str(processed_path / "interactions.parquet"))
        course_stats = spark.read.parquet(str(processed_path / "course_stats.parquet"))
        users = spark.read.parquet(str(processed_path / "users.parquet"))
        items = spark.read.parquet(str(processed_path / "items.parquet"))

        recommender = ALSRecommender(config)
        recommender.load(model_path)

        # ALS generates candidate items. Hybrid scoring performs the final ranking.
        candidate_count = int(config["recommendation"]["top_k"]) * 5
        als_candidates = recommender.recommend_for_all_users(candidate_count)

        service = RecommendationService(config)
        recommendations = service.build_recommendations(
            als_candidates=als_candidates,
            interactions=interactions,
            course_stats=course_stats,
            users=users,
            items=items,
        )

        recommendations.write.mode("overwrite").parquet(str(output_path))

        print("Recommendations generated successfully.")
        print(f"Output path: {output_path}")
        print(f"Rows: {recommendations.count()}")

        recommendations.orderBy("user_idx", "rank").show(20, truncate=False)

    finally:
        spark.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hybrid_default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    generate_recommendations(config)


if __name__ == "__main__":
    main()
