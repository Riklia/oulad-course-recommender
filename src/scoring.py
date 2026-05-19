from typing import Any

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


class HybridScorer:
    def __init__(self, config: dict[str, Any]):
        self.config = config

    def get_enabled_components(self) -> dict[str, dict[str, Any]]:
        components = self.config["scoring"]["components"]

        enabled = {
            name: component
            for name, component in components.items()
            if component.get("enabled", False)
        }

        if not enabled:
            raise ValueError("At least one scoring component must be enabled.")

        return enabled

    def get_component_weights(self) -> dict[str, float]:
        enabled_components = self.get_enabled_components()
        weights = {
            name: float(component["weight"])
            for name, component in enabled_components.items()
        }

        if not self.config["scoring"].get("normalize_weights", True):
            return weights

        total_weight = sum(weights.values())

        if total_weight <= 0:
            raise ValueError("Sum of enabled component weights must be positive.")

        return {
            name: weight / total_weight
            for name, weight in weights.items()
        }

    def score(self, candidates: DataFrame) -> DataFrame:
        enabled_components = self.get_enabled_components()
        weights = self.get_component_weights()

        score_expr = F.lit(0.0)

        for name, component in enabled_components.items():
            column_name = component["column"]
            weight = weights[name]

            if column_name not in candidates.columns:
                raise ValueError(
                    f"Scoring component '{name}' expects missing column '{column_name}'."
                )

            candidates = candidates.withColumn(
                column_name,
                F.coalesce(F.col(column_name), F.lit(0.0)),
            )

            score_expr = score_expr + F.lit(weight) * F.col(column_name)

        return candidates.withColumn("final_score", score_expr)
