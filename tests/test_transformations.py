import csv
import pytest

from transform_silver import TELEMETRY_SCHEMA, get_spark_session, transform_to_silver
from transform_gold import build_battery_health_alerts

HEADER = [
    "event_id",
    "vehicle_id",
    "event_timestamp",
    "battery_temp_c",
    "soc_pct",
    "engine_rpm",
    "speed_kmh",
    "fuel_rate_lph",
    "error_code",
]


@pytest.fixture(scope="session")
def spark():
    session = get_spark_session("HybridFleetTests")
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def load_test_df(spark, tmp_path, rows):
    csv_path = tmp_path / "test_telemetry.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return spark.read.option("header", True).schema(TELEMETRY_SCHEMA).csv(str(csv_path))


def test_silver_deduplication_and_filtering(spark, tmp_path):
    rows = [
        # Valid row + exact duplicate
        ["EVT-1", "HYB-001", "2026-12-10T10:00:00", 32.0, 80.0, 0, 30.0, 0.0, ""],
        ["EVT-1", "HYB-001", "2026-12-10T10:00:00", 32.0, 80.0, 0, 30.0, 0.0, ""],
        # Invalid out-of-range SoC
        ["EVT-2", "HYB-001", "2026-12-10T10:01:00", 33.0, 135.0, 2000, 60.0, 5.5, ""],
        # Null battery temperature
        ["EVT-3", "HYB-001", "2026-12-10T10:02:00", "", 75.0, 0, 20.0, 0.0, ""],
    ]
    df_bronze = load_test_df(spark, tmp_path, rows)
    df_silver = transform_to_silver(df_bronze)

    result = df_silver.collect()
    assert len(result) == 1
    assert result[0]["event_id"] == "EVT-1"
    assert result[0]["driving_mode"] == "EV"


def test_silver_thermal_anomaly_detection(spark, tmp_path):
    rows = [
        ["EVT-10", "HYB-007", "2026-12-10T10:00:00", 31.0, 70.0, 1800, 60.0, 5.0, ""],
        ["EVT-11", "HYB-007", "2026-12-10T10:01:00", 32.0, 69.0, 1900, 62.0, 5.2, ""],
        ["EVT-12", "HYB-007", "2026-12-10T10:02:00", 78.5, 68.0, 2100, 65.0, 6.0, "P0A80"],
    ]
    df_bronze = load_test_df(spark, tmp_path, rows)
    df_silver = transform_to_silver(df_bronze)

    anomalies = df_silver.filter("is_thermal_anomaly = true").collect()
    assert len(anomalies) == 1
    assert anomalies[0]["event_id"] == "EVT-12"


def test_gold_battery_health_alerts_critical(spark, tmp_path):
    rows = [
        [f"EVT-{i}", "HYB-007", f"2026-12-10T10:{i:02d}:00", 75.0, 60.0, 2000, 55.0, 5.0, "P0A80"]
        for i in range(25)
    ]
    df_bronze = load_test_df(spark, tmp_path, rows)
    df_silver = transform_to_silver(df_bronze)
    df_alerts = build_battery_health_alerts(df_silver)

    result = df_alerts.collect()
    assert len(result) == 1
    assert result[0]["vehicle_id"] == "HYB-007"
    assert result[0]["health_status"] == "CRITICAL"
    assert result[0]["p0a80_error_count"] == 25