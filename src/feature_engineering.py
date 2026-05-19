from pyspark.ml.feature import StringIndexer
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def build_item_id(df: DataFrame) -> DataFrame:
    return df.withColumn(
        "item_id",
        F.concat_ws("_", F.col("code_module"), F.col("code_presentation")),
    )


def normalize_column(df: DataFrame, input_col: str, output_col: str) -> DataFrame:
    stats = df.select(
        F.min(F.col(input_col)).alias("min_value"),
        F.max(F.col(input_col)).alias("max_value"),
    ).collect()[0]

    min_value = stats["min_value"] or 0.0
    max_value = stats["max_value"] or 0.0

    if max_value == min_value:
        return df.withColumn(output_col, F.lit(0.0))

    return df.withColumn(
        output_col,
        (F.col(input_col) - F.lit(min_value))
        / (F.lit(max_value) - F.lit(min_value)),
    )


def aggregate_vle_activity(student_vle: DataFrame) -> DataFrame:
    return (
        build_item_id(student_vle)
        .withColumnRenamed("id_student", "user_id")
        .groupBy("user_id", "item_id")
        .agg(
            F.sum("sum_click").alias("total_clicks"),
            F.countDistinct("date").alias("active_days"),
            F.count("*").alias("activity_events"),
        )
    )


def aggregate_assessment_features(
    student_assessment: DataFrame,
    assessments: DataFrame,
) -> DataFrame:
    assessment_joined = (
        student_assessment
        .join(assessments, on="id_assessment", how="left")
        .transform(build_item_id)
        .withColumnRenamed("id_student", "user_id")
    )

    return (
        assessment_joined
        .groupBy("user_id", "item_id")
        .agg(
            F.avg("score").alias("avg_assessment_score"),
            F.count("*").alias("submitted_assessments"),
        )
    )


def build_interactions(
    student_info: DataFrame,
    vle_activity: DataFrame,
    assessment_features: DataFrame,
) -> DataFrame:
    student_info = (
        build_item_id(student_info)
        .withColumnRenamed("id_student", "user_id")
    )

    return (
        student_info
        .select(
            "user_id",
            "item_id",
            "code_module",
            "code_presentation",
            "gender",
            "region",
            "highest_education",
            "imd_band",
            "age_band",
            "num_of_prev_attempts",
            "studied_credits",
            "disability",
            "final_result",
        )
        .join(vle_activity, on=["user_id", "item_id"], how="left")
        .join(assessment_features, on=["user_id", "item_id"], how="left")
        .fillna({
            "total_clicks": 0,
            "active_days": 0,
            "activity_events": 0,
            "avg_assessment_score": 0.0,
            "submitted_assessments": 0,
        })
    )


def add_success_signal(interactions: DataFrame) -> DataFrame:
    # Failed attempts still indicate stronger learning intent than early withdrawal.
    return interactions.withColumn(
        "success_signal",
        F.when(F.col("final_result") == "Distinction", F.lit(1.0))
         .when(F.col("final_result") == "Pass", F.lit(0.8))
         .when(F.col("final_result") == "Fail", F.lit(0.3))
         .otherwise(F.lit(0.0)),
    )


def add_interaction_score(interactions: DataFrame) -> DataFrame:
    interactions = normalize_column(interactions, "total_clicks", "norm_clicks")
    interactions = normalize_column(interactions, "active_days", "norm_active_days")
    interactions = normalize_column(
        interactions,
        "avg_assessment_score",
        "norm_assessment_score",
    )

    # Explicit ratings are unavailable, so this implicit preference score combines
    # behavioral engagement, academic performance, and final course outcome.
    return interactions.withColumn(
        "interaction_score",
        0.45 * F.col("norm_clicks")
        + 0.15 * F.col("norm_active_days")
        + 0.25 * F.col("norm_assessment_score")
        + 0.15 * F.col("success_signal"),
    )


def add_als_indices(interactions: DataFrame) -> DataFrame:
    # ALS in Spark requires integer ids, but raw ids are preserved for UI and logs.
    user_indexer = StringIndexer(
        inputCol="user_id",
        outputCol="user_idx",
        handleInvalid="skip",
    ).fit(interactions)

    item_indexer = StringIndexer(
        inputCol="item_id",
        outputCol="item_idx",
        handleInvalid="skip",
    ).fit(interactions)

    return (
        item_indexer
        .transform(user_indexer.transform(interactions))
        .withColumn("user_idx", F.col("user_idx").cast("int"))
        .withColumn("item_idx", F.col("item_idx").cast("int"))
    )


def build_course_stats(
    interactions: DataFrame,
    bayesian_alpha: float,
    bayesian_beta: float,
) -> DataFrame:
    course_stats = (
        interactions
        .withColumn(
            "success_binary",
            F.when(F.col("final_result").isin("Pass", "Distinction"), F.lit(1))
             .otherwise(F.lit(0)),
        )
        .groupBy("item_idx", "item_id", "code_module", "code_presentation")
        .agg(
            F.countDistinct("user_id").alias("n_users"),
            F.sum("total_clicks").alias("total_clicks"),
            F.avg("interaction_score").alias("avg_interaction_score"),
            F.sum("success_binary").alias("success_count"),
            F.count("*").alias("total_count"),
        )
    )

    course_stats = normalize_column(course_stats, "n_users", "popularity_score")

    # Smoothing avoids over-trusting small courses with unstable success rates.
    course_stats = course_stats.withColumn(
        "bayesian_score",
        (F.col("success_count") + F.lit(bayesian_alpha))
        / (F.col("total_count") + F.lit(bayesian_alpha) + F.lit(bayesian_beta)),
    )

    module_stats = (
        interactions
        .groupBy("code_module")
        .agg(F.avg("interaction_score").alias("module_affinity_score"))
    )

    return course_stats.join(module_stats, on="code_module", how="left")


def build_users_table(interactions: DataFrame) -> DataFrame:
    return (
        interactions
        .select(
            "user_idx",
            "user_id",
            "gender",
            "region",
            "highest_education",
            "imd_band",
            "age_band",
            "num_of_prev_attempts",
            "studied_credits",
            "disability",
        )
        .dropDuplicates(["user_idx"])
    )


def build_items_table(interactions: DataFrame) -> DataFrame:
    return (
        interactions
        .select(
            "item_idx",
            "item_id",
            "code_module",
            "code_presentation",
        )
        .dropDuplicates(["item_idx"])
    )
