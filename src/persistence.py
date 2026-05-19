from pathlib import Path

from pyspark.sql import DataFrame


def save_processed_tables(
    processed_path: Path,
    interactions: DataFrame,
    course_stats: DataFrame,
    users: DataFrame,
    items: DataFrame,
) -> None:
    interactions.write.mode("overwrite").parquet(
        str(processed_path / "interactions.parquet")
    )
    course_stats.write.mode("overwrite").parquet(
        str(processed_path / "course_stats.parquet")
    )
    users.write.mode("overwrite").parquet(
        str(processed_path / "users.parquet")
    )
    items.write.mode("overwrite").parquet(
        str(processed_path / "items.parquet")
    )
