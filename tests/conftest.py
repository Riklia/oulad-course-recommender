import os
import sys

import pytest

from src.spark import get_spark


@pytest.fixture(scope="session")
def spark():
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark_session = get_spark("OULADRecommenderTests")
    spark_session.sparkContext.setLogLevel("ERROR")

    yield spark_session

    spark_session.stop()