import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RECOMMENDATION_LOG_COLUMNS = [
    "timestamp",
    "model_version",
    "config_name",
    "user_id",
    "user_idx",
    "item_id",
    "item_idx",
    "rank",
    "als_score",
    "als_score_normalized",
    "popularity_score",
    "bayesian_score",
    "module_affinity_score",
    "final_score",
    "explanation",
]


FEEDBACK_LOG_COLUMNS = [
    "timestamp",
    "model_version",
    "config_name",
    "user_id",
    "user_idx",
    "item_id",
    "item_idx",
    "rank",
    "event_type",
    "final_score",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_csv_exists(path: Path, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()


class RecommendationLogger:
    def __init__(
        self,
        log_path: str | Path,
        model_version: str,
        config_name: str,
    ):
        self.log_path = Path(log_path)
        self.model_version = model_version
        self.config_name = config_name
        ensure_csv_exists(self.log_path, RECOMMENDATION_LOG_COLUMNS)

    def log_many(self, recommendations: list[dict[str, Any]]) -> None:
        timestamp = utc_now_iso()

        rows = []
        for recommendation in recommendations:
            rows.append({
                "timestamp": timestamp,
                "model_version": self.model_version,
                "config_name": self.config_name,
                "user_id": recommendation.get("user_id"),
                "user_idx": recommendation.get("user_idx"),
                "item_id": recommendation.get("item_id"),
                "item_idx": recommendation.get("item_idx"),
                "rank": recommendation.get("rank"),
                "als_score": recommendation.get("als_score"),
                "als_score_normalized": recommendation.get("als_score_normalized"),
                "popularity_score": recommendation.get("popularity_score"),
                "bayesian_score": recommendation.get("bayesian_score"),
                "module_affinity_score": recommendation.get("module_affinity_score"),
                "final_score": recommendation.get("final_score"),
                "explanation": recommendation.get("explanation"),
            })

        with self.log_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=RECOMMENDATION_LOG_COLUMNS)
            writer.writerows(rows)


class FeedbackLogger:
    def __init__(
        self,
        log_path: str | Path,
        model_version: str,
        config_name: str,
    ):
        self.log_path = Path(log_path)
        self.model_version = model_version
        self.config_name = config_name
        ensure_csv_exists(self.log_path, FEEDBACK_LOG_COLUMNS)

    def log_event(
        self,
        recommendation: dict[str, Any],
        event_type: str,
    ) -> None:
        row = {
            "timestamp": utc_now_iso(),
            "model_version": self.model_version,
            "config_name": self.config_name,
            "user_id": recommendation.get("user_id"),
            "user_idx": recommendation.get("user_idx"),
            "item_id": recommendation.get("item_id"),
            "item_idx": recommendation.get("item_idx"),
            "rank": recommendation.get("rank"),
            "event_type": event_type,
            "final_score": recommendation.get("final_score"),
        }

        with self.log_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FEEDBACK_LOG_COLUMNS)
            writer.writerow(row)
