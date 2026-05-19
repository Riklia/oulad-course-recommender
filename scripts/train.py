"""
Train the ALS collaborative filtering model on processed OULAD interactions.

This script expects the processed tables to already exist. It loads
`interactions.parquet`, trains an ALS model using the implicit interaction score,
and saves the trained model.

Inputs:
    data/processed/interactions.parquet

Outputs:
    artifacts/als_model
    artifacts/metrics.json

Run:
    python scripts/train.py --config configs/hybrid_default.yaml
"""

import argparse
import json
from pathlib import Path
from typing import Any

from pyspark.sql import functions as F

from src.load_config import load_config
from src.models.als_recommender import ALSRecommender
from src.spark import get_spark


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def compute_training_metrics(predictions) -> dict[str, float]:
    valid_predictions = predictions.where(F.col("als_score").isNotNull())

    metrics_row = (
        valid_predictions
        .withColumn(
            "squared_error",
            F.pow(F.col("interaction_score") - F.col("als_score"), 2),
        )
        .agg(
            F.sqrt(F.avg("squared_error")).alias("rmse"),
            F.count("*").alias("n_predictions"),
        )
        .collect()[0]
    )

    return {
        "rmse": float(metrics_row["rmse"]),
        "n_predictions": int(metrics_row["n_predictions"]),
    }


def save_metrics(metrics: dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def train(config: dict[str, Any]) -> None:
    processed_path = Path(config["data"]["processed_path"])
    artifacts_path = Path("artifacts")
    als_model_path = artifacts_path / "als_model"
    metrics_path = artifacts_path / "metrics.json"

    ensure_directory(artifacts_path)

    spark = get_spark("OULADALS training")

    try:
        interactions = spark.read.parquet(str(processed_path / "interactions.parquet"))

        recommender = ALSRecommender(config)
        model = recommender.train(interactions)
        recommender.save(als_model_path)

        training_pairs = interactions.select(
            "user_idx",
            "item_idx",
            "interaction_score",
        )

        predictions = (
            recommender
            .transform(training_pairs)
            .where(F.col("als_score").isNotNull())
        )

        metrics = compute_training_metrics(predictions)
        save_metrics(metrics, metrics_path)

        print("ALS model trained successfully.")
        print(f"Model path: {als_model_path}")
        print(f"Metrics path: {metrics_path}")
        print(json.dumps(metrics, indent=2))

    finally:
        spark.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hybrid_default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    train(config)


if __name__ == "__main__":
    main()
