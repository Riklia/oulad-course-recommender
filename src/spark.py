import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession


def get_spark(app_name: str = "OULADCourseRecommender") -> SparkSession:
    warehouse_dir = Path("tmp/spark-warehouse").absolute()
    warehouse_dir.mkdir(parents=True, exist_ok=True)

    python_executable = sys.executable

    os.environ["PYSPARK_PYTHON"] = python_executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_executable

    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[1]")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.default.parallelism", "1")
        .config("spark.driver.memory", "1g")
        .config("spark.ui.enabled", "false")
        .config("spark.python.worker.reuse", "false")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.warehouse.dir", warehouse_dir.as_uri())
        .getOrCreate()
    )