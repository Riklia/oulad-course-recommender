"""
Build the processed training tables from raw OULAD csv files.

This script is the first step of the offline recommendation pipeline. It reads
the original OULAD tables, aggregates student activity and assessment history,
and converts them into a compact user-course interaction dataset.

The main output is `interactions.parquet`, where each row represents one
student-course pair. Since OULAD does not contain explicit ratings, the script
constructs implicit interaction score from clicks, active learning days,
assessment performance, and final course outcome.

Outputs:
    data/processed/interactions.parquet
    data/processed/course_stats.parquet
    data/processed/users.parquet
    data/processed/items.parquet

Run:
    python scripts/prepare_data.py --config configs/hybrid_default.yaml
"""

import argparse
from pathlib import Path
from typing import Any

from src.load_config import load_config
from src.data_loader import read_oulad_tables
from src.feature_engineering import (
    add_als_indices,
    add_interaction_score,
    add_success_signal,
    aggregate_assessment_features,
    aggregate_vle_activity,
    build_course_stats,
    build_interactions,
    build_items_table,
    build_users_table,
)
from src.persistence import save_processed_tables
from src.spark import get_spark


def print_dataset_summary(
    interactions,
    users,
    items,
    course_stats,
) -> None:
    print("Prepared data successfully.")
    print(f"Interactions: {interactions.count()}")
    print(f"Users: {users.count()}")
    print(f"Items: {items.count()}")
    print(f"Course stats: {course_stats.count()}")


def prepare_data(config: dict[str, Any]) -> None:
    raw_path = Path(config["data"]["raw_path"])
    processed_path = Path(config["data"]["processed_path"])
    processed_path.mkdir(parents=True, exist_ok=True)

    spark = get_spark()

    try:
        tables = read_oulad_tables(spark, raw_path)

        vle_activity = aggregate_vle_activity(tables["student_vle"])
        assessment_features = aggregate_assessment_features(
            tables["student_assessment"],
            tables["assessments"],
        )

        interactions = build_interactions(
            tables["student_info"],
            vle_activity,
            assessment_features,
        )
        interactions = add_success_signal(interactions)
        interactions = add_interaction_score(interactions)
        interactions = add_als_indices(interactions)

        course_stats = build_course_stats(
            interactions,
            bayesian_alpha=float(config["bayesian"]["alpha"]),
            bayesian_beta=float(config["bayesian"]["beta"]),
        )

        users = build_users_table(interactions)
        items = build_items_table(interactions)

        save_processed_tables(
            processed_path=processed_path,
            interactions=interactions,
            course_stats=course_stats,
            users=users,
            items=items,
        )

        print_dataset_summary(interactions, users, items, course_stats)

    finally:
        spark.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/hybrid_default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    prepare_data(config)


if __name__ == "__main__":
    main()