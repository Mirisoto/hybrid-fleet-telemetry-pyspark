from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from transform_silver import get_spark_session


def build_fleet_daily_kpis(df_silver: DataFrame) -> DataFrame:
    """Aggregate daily powertrain efficiency and usage KPIs per vehicle."""
    return (
        df_silver.groupBy("event_date", "vehicle_id")
        .agg(
            F.count("event_id").alias("total_readings"),
            F.round(
                F.avg(F.when(F.col("driving_mode") == "EV", 100.0).otherwise(0.0)), 2
            ).alias("ev_mode_pct"),
            F.round(F.avg("speed_kmh"), 2).alias("avg_speed_kmh"),
            F.round(F.avg("soc_pct"), 2).alias("avg_soc_pct"),
            F.round(F.avg("fuel_rate_lph"), 2).alias("avg_fuel_rate_lph"),
            F.round(F.avg("battery_temp_c"), 2).alias("avg_battery_temp_c"),
            F.round(F.max("battery_temp_c"), 2).alias("max_battery_temp_c"),
            F.sum(F.when(F.col("is_thermal_anomaly"), 1).otherwise(0)).alias(
                "thermal_anomaly_count"
            ),
        )
        .orderBy("event_date", "vehicle_id")
    )


def build_battery_health_alerts(df_silver: DataFrame) -> DataFrame:
    """Identify vehicles requiring predictive maintenance based on thermal anomalies."""
    df_agg = df_silver.groupBy("vehicle_id").agg(
        F.count("event_id").alias("total_readings"),
        F.sum(F.when(F.col("is_thermal_anomaly"), 1).otherwise(0)).alias(
            "anomaly_events"
        ),
        F.sum(F.when(F.col("error_code") == "P0A80", 1).otherwise(0)).alias(
            "p0a80_error_count"
        ),
        F.round(F.max("battery_temp_c"), 2).alias("peak_battery_temp_c"),
        F.round(F.max("temp_z_score"), 2).alias("max_temp_z_score"),
        F.max("event_timestamp").alias("last_seen_at"),
    )

    return (
        df_agg.withColumn(
            "anomaly_rate_pct",
            F.round((F.col("anomaly_events") / F.col("total_readings")) * 100.0, 2),
        )
        .withColumn(
            "health_status",
            F.when(
                (F.col("p0a80_error_count") >= 20) | (F.col("anomaly_rate_pct") >= 2.0),
                F.lit("CRITICAL"),
            )
            .when(
                (F.col("anomaly_events") >= 10) | (F.col("peak_battery_temp_c") >= 60.0),
                F.lit("WARNING"),
            )
            .otherwise(F.lit("HEALTHY")),
        )
        .orderBy(F.col("anomaly_events").desc())
    )


def run_gold_pipeline(
    silver_path: str = "data/silver/telemetry_delta",
    gold_kpis_path: str = "data/gold/fleet_daily_kpis",
    gold_alerts_path: str = "data/gold/battery_health_alerts",
) -> None:
    spark = get_spark_session("HybridFleetGold")
    spark.sparkContext.setLogLevel("WARN")

    try:
        df_silver = spark.read.format("delta").load(silver_path)

        df_kpis = build_fleet_daily_kpis(df_silver)
        df_alerts = build_battery_health_alerts(df_silver)

        df_kpis.write.format("delta").mode("overwrite").save(gold_kpis_path)
        df_alerts.write.format("delta").mode("overwrite").save(gold_alerts_path)

        print(f"Gold KPIs saved to {gold_kpis_path} ({df_kpis.count():,} rows)")
        print(f"Gold Alerts saved to {gold_alerts_path} ({df_alerts.count():,} rows)")
        print("\nTop 5 vehicles by thermal anomaly events:")
        df_alerts.show(5, truncate=False)
    finally:
        spark.stop()


if __name__ == "__main__":
    run_gold_pipeline()