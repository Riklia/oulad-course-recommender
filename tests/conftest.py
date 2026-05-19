import pytest

from src.spark import get_spark


@pytest.fixture(scope="session")
def spark():
    spark_session = get_spark("OULADRecommenderTests")
    yield spark_session
    spark_session.stop()
