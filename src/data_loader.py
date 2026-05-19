from pathlib import Path

from pyspark.sql import DataFrame, SparkSession


OULAD_TABLES = {
    "courses": "courses.csv",
    "student_info": "studentInfo.csv",
    "student_vle": "studentVle.csv",
    "assessments": "assessments.csv",
    "student_assessment": "studentAssessment.csv",
}


def read_csv(spark: SparkSession, path: Path) -> DataFrame:
    return (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(path))
    )


def read_oulad_tables(spark: SparkSession, raw_path: Path) -> dict[str, DataFrame]:
    missing_files = [
        filename
        for filename in OULAD_TABLES.values()
        if not (raw_path / filename).exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Missing required OULAD files in {raw_path}: {missing_files}"
        )

    return {
        table_name: read_csv(spark, raw_path / filename)
        for table_name, filename in OULAD_TABLES.items()
    }
