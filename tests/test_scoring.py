import pytest

from src.scoring import HybridScorer


@pytest.fixture
def hybrid_config():
    return {
        "scoring": {
            "normalize_weights": True,
            "components": {
                "als": {
                    "enabled": True,
                    "weight": 0.6,
                    "column": "als_score",
                },
                "popularity": {
                    "enabled": True,
                    "weight": 0.2,
                    "column": "popularity_score",
                },
                "bayesian": {
                    "enabled": True,
                    "weight": 0.2,
                    "column": "bayesian_score",
                },
                "module_affinity": {
                    "enabled": False,
                    "weight": 0.0,
                    "column": "module_affinity_score",
                },
            },
        }
    }


def test_hybrid_scorer_computes_weighted_final_score(spark, hybrid_config):
    df = spark.createDataFrame(
        [
            (0.8, 0.5, 0.7),
        ],
        ["als_score", "popularity_score", "bayesian_score"],
    )

    scorer = HybridScorer(hybrid_config)
    result = scorer.score(df)
    row = result.collect()[0]

    expected = 0.6 * 0.8 + 0.2 * 0.5 + 0.2 * 0.7

    assert row["final_score"] == pytest.approx(expected)


def test_hybrid_scorer_treats_missing_component_score_as_zero(spark, hybrid_config):
    df = spark.createDataFrame(
        [
            (0.8, None, 0.7),
        ],
        "als_score double, popularity_score double, bayesian_score double",
    )

    scorer = HybridScorer(hybrid_config)
    result = scorer.score(df)
    row = result.collect()[0]

    expected = 0.6 * 0.8 + 0.2 * 0.0 + 0.2 * 0.7

    assert row["final_score"] == pytest.approx(expected)


def test_hybrid_scorer_raises_when_no_components_enabled():
    config = {
        "scoring": {
            "normalize_weights": True,
            "components": {
                "als": {
                    "enabled": False,
                    "weight": 1.0,
                    "column": "als_score",
                },
            },
        }
    }

    scorer = HybridScorer(config)

    with pytest.raises(ValueError, match="At least one scoring component"):
        scorer.score(None)

def test_hybrid_scorer_raises_when_component_column_is_missing(spark, hybrid_config):
    df = spark.createDataFrame(
        [(0.8, 0.5)],
        ["als_score", "popularity_score"],
    )

    scorer = HybridScorer(hybrid_config)

    with pytest.raises(ValueError, match="expects missing column 'bayesian_score'"):
        scorer.score(df)
