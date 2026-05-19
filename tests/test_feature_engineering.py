import pytest
from pyspark.sql import functions as F

from src.feature_engineering import (
    add_als_indices,
    add_interaction_score,
    add_success_signal,
    aggregate_assessment_features,
    aggregate_vle_activity,
    build_course_stats,
    build_interactions,
    build_item_id,
    normalize_column,
)


def collect_single_row(df):
    rows = df.collect()
    assert len(rows) == 1
    return rows[0]


def test_build_item_id_creates_module_presentation_identifier(spark):
    df = spark.createDataFrame(
        [("AAA", "2013J")],
        ["code_module", "code_presentation"],
    )

    result = build_item_id(df)
    row = collect_single_row(result)

    assert row["item_id"] == "AAA_2013J"


def test_normalize_column_scales_values_to_zero_one_range(spark):
    df = spark.createDataFrame(
        [(10,), (20,), (30,)],
        ["value"],
    )

    result = normalize_column(df, "value", "norm_value")
    values = [row["norm_value"] for row in result.orderBy("value").collect()]

    assert values == [0.0, 0.5, 1.0]


def test_normalize_column_returns_zero_when_values_are_constant(spark):
    df = spark.createDataFrame(
        [(5,), (5,)],
        ["value"],
    )

    result = normalize_column(df, "value", "norm_value")
    values = [row["norm_value"] for row in result.collect()]

    assert values == [0.0, 0.0]


def test_aggregate_vle_activity_groups_clicks_by_user_and_item(spark):
    student_vle = spark.createDataFrame(
        [
            ("AAA", "2013J", 1, 10, 3),
            ("AAA", "2013J", 1, 11, 7),
            ("AAA", "2013J", 1, 11, 5),
            ("BBB", "2014B", 2, 20, 4),
        ],
        ["code_module", "code_presentation", "id_student", "date", "sum_click"],
    )

    result = aggregate_vle_activity(student_vle)

    row = (
        result
        .where((F.col("user_id") == 1) & (F.col("item_id") == "AAA_2013J"))
        .collect()[0]
    )

    assert row["total_clicks"] == 15
    assert row["active_days"] == 2
    assert row["activity_events"] == 3


def test_aggregate_assessment_features_computes_average_score_per_user_item(spark):
    assessments = spark.createDataFrame(
        [
            (101, "AAA", "2013J"),
            (102, "AAA", "2013J"),
            (201, "BBB", "2014B"),
        ],
        ["id_assessment", "code_module", "code_presentation"],
    )

    student_assessment = spark.createDataFrame(
        [
            (101, 1, 80.0),
            (102, 1, 100.0),
            (201, 2, 60.0),
        ],
        ["id_assessment", "id_student", "score"],
    )

    result = aggregate_assessment_features(student_assessment, assessments)

    row = (
        result
        .where((F.col("user_id") == 1) & (F.col("item_id") == "AAA_2013J"))
        .collect()[0]
    )

    assert row["avg_assessment_score"] == 90.0
    assert row["submitted_assessments"] == 2


def test_build_interactions_fills_missing_activity_and_assessment_features(spark):
    student_info = spark.createDataFrame(
        [
            (
                "AAA",
                "2013J",
                1,
                "M",
                "Region",
                "HE Qualification",
                "20-30%",
                "25-34",
                0,
                60,
                "N",
                "Pass",
            )
        ],
        [
            "code_module",
            "code_presentation",
            "id_student",
            "gender",
            "region",
            "highest_education",
            "imd_band",
            "age_band",
            "num_of_prev_attempts",
            "studied_credits",
            "disability",
            "final_result",
        ],
    )

    vle_activity = spark.createDataFrame(
        [],
        "user_id int, item_id string, total_clicks int, active_days int, activity_events int",
    )

    assessment_features = spark.createDataFrame(
        [],
        "user_id int, item_id string, avg_assessment_score double, submitted_assessments int",
    )

    result = build_interactions(student_info, vle_activity, assessment_features)
    row = collect_single_row(result)

    assert row["user_id"] == 1
    assert row["item_id"] == "AAA_2013J"
    assert row["total_clicks"] == 0
    assert row["active_days"] == 0
    assert row["avg_assessment_score"] == 0.0
    assert row["submitted_assessments"] == 0


@pytest.mark.parametrize(
    ("final_result", "expected_signal"),
    [
        ("Distinction", 1.0),
        ("Pass", 0.8),
        ("Fail", 0.3),
        ("Withdrawn", 0.0),
    ],
)
def test_add_success_signal_maps_final_result_to_numeric_value(
    spark,
    final_result,
    expected_signal,
):
    df = spark.createDataFrame(
        [(final_result,)],
        ["final_result"],
    )

    result = add_success_signal(df)
    row = collect_single_row(result)

    assert row["success_signal"] == expected_signal


def test_add_interaction_score_combines_normalized_features_and_success_signal(spark):
    df = spark.createDataFrame(
        [
            (1, 10, 1, 50.0, 0.8),
            (2, 20, 2, 100.0, 1.0),
        ],
        [
            "user_id",
            "total_clicks",
            "active_days",
            "avg_assessment_score",
            "success_signal",
        ],
    )

    result = add_interaction_score(df)

    rows = {
        row["user_id"]: row
        for row in result.collect()
    }

    assert rows[1]["interaction_score"] == pytest.approx(0.12)
    assert rows[2]["interaction_score"] == pytest.approx(1.0)


def test_build_course_stats_computes_popularity_and_bayesian_scores(spark):
    interactions = spark.createDataFrame(
        [
            (0, "AAA_2013J", "AAA", "2013J", 1, 10, 0.5, "Pass"),
            (0, "AAA_2013J", "AAA", "2013J", 2, 20, 0.7, "Distinction"),
            (1, "BBB_2014B", "BBB", "2014B", 3, 5, 0.2, "Fail"),
        ],
        [
            "item_idx",
            "item_id",
            "code_module",
            "code_presentation",
            "user_id",
            "total_clicks",
            "interaction_score",
            "final_result",
        ],
    )

    result = build_course_stats(
        interactions,
        bayesian_alpha=2.0,
        bayesian_beta=5.0,
    )

    aaa = result.where(F.col("item_id") == "AAA_2013J").collect()[0]
    bbb = result.where(F.col("item_id") == "BBB_2014B").collect()[0]

    assert aaa["n_users"] == 2
    assert aaa["success_count"] == 2
    assert aaa["total_count"] == 2
    assert aaa["bayesian_score"] == pytest.approx(4 / 9)

    assert bbb["n_users"] == 1
    assert bbb["success_count"] == 0
    assert bbb["bayesian_score"] == pytest.approx(2 / 8)


def test_add_als_indices_adds_integer_user_and_item_columns(spark):
    interactions = spark.createDataFrame(
        [
            (101, "AAA_2013J", 0.7),
            (102, "BBB_2014B", 0.9),
        ],
        ["user_id", "item_id", "interaction_score"],
    )

    result = add_als_indices(interactions)
    rows = result.collect()

    assert "user_idx" in result.columns
    assert "item_idx" in result.columns

    assert all(isinstance(row["user_idx"], int) for row in rows)
    assert all(isinstance(row["item_idx"], int) for row in rows)
