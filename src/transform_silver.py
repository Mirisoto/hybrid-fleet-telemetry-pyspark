import os
from delta import DeltaTable, configure_spark_with_delta_pip
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)


TELEMETRY_SCHEMA = StructType(
    [
        StructField("event_id", StringType(), False),
        StructField("vehicle_id", StringType(), False),
        StructField("event_timestamp", TimestampType(), False),
        StructField("battery_temp_c", DoubleType(), True),
        StructField("soc_pct", DoubleType(), True),
        StructField("engine_rpm", IntegerType(), True),
        StructField("speed_kmh", DoubleType(), True),
        StructField("fuel_rate_lph", DoubleType(), True),
        StructField("error_code", StringType(), True),
    ]
)


def get_spark_session(app_name: str = "HybridFleetTelemetry") -> SparkSession:
    """Create a SparkSession configured with Delta Lake support."""
    builder = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .config("spark.sql.shuffle.partitions", "8")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()


def transform_to_silver(df: DataFrame) -> DataFrame:
    """Clean, deduplicate, enrich, and flag thermal anomalies in telemetry data."""
    # 1. Deduplicate by event_id using Window Function
    dedup_window = Window.partitionBy("event_id").orderBy(F.col("event_timestamp").desc())
    df_dedup = (
        df.withColumn("_rn", F.row_number().over(dedup_window))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )

    # 2. Filter out null and out-of-range sensor readings
    df_clean = df_dedup.filter(
        F.col("battery_temp_c").isNotNull()
        & F.col("soc_pct").isNotNull()
        & F.col("soc_pct").between(0.0, 100.0)
        & F.col("battery_temp_c").between(-30.0, 120.0)
    )

    # 3. Enrich with event_date and hybrid driving mode
    df_enriched = df_clean.withColumn(
        "event_date", F.to_date("event_timestamp")
    ).withColumn(
        "driving_mode",
        F.when(F.col("speed_kmh") == 0.0, F.lit("IDLE"))
        .when(F.col("engine_rpm") == 0, F.lit("EV"))
        .otherwise(F.lit("HYBRID_ICE")),
    )

    # 4. Statistical thermal anomaly detection (per-vehicle Z-score)
    vehicle_window = Window.partitionBy("vehicle_id")
    df_stats = (
        df_enriched.withColumn("_mean_temp", F.avg("battery_temp_c").over(vehicle_window))
        .withColumn("_std_temp", F.stddev("battery_temp_c").over(vehicle_window))
        .withColumn(
            "temp_z_score",
            F.when(
                (F.col("_std_temp").isNotNull()) & (F.col("_std_temp") > 0),
                F.round(
                    (F.col("battery_temp_c") - F.col("_mean_temp")) / F.col("_std_temp"),
                    2,
                ),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "is_thermal_anomaly",
            (F.col("temp_z_score") > 3.0) | (F.col("battery_temp_c") >= 60.0),
        )
        .drop("_mean_temp", "_std_temp")
    )

    return df_stats


def write_silver_delta(spark: SparkSession, df: DataFrame, output_path: str) -> None:
    """Idempotent write to Delta Lake using MERGE (upsert) if table exists."""
    if os.path.exists(output_path) and DeltaTable.isDeltaTable(spark, output_path):
        delta_table = DeltaTable.forPath(spark, output_path)
        (
            delta_table.alias("target")
            .merge(df.alias("source"), "target.event_id = source.event_id")
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )
        print(f"Silver Delta table merged (idempotent upsert) at {output_path}")
    else:
        (
            df.write.format("delta")
            .mode("overwrite")
            .partitionBy("event_date")
            .save(output_path)
        )
        print(f"Silver Delta table created at {output_path}")


def run_silver_pipeline(
    bronze_path: str = "data/bronze/telemetry_raw.csv",
    silver_path: str = "data/silver/telemetry_delta",
) -> None:
    spark = get_spark_session("HybridFleetSilver")
    spark.sparkContext.setLogLevel("WARN")

    try:
        df_bronze = (
            spark.read.option("header", True)
            .schema(TELEMETRY_SCHEMA)
            .csv(bronze_path)
        )
        bronze_count = df_bronze.count()

        df_silver = transform_to_silver(df_bronze)
        silver_count = df_silver.count()
        anomaly_count = df_silver.filter(F.col("is_thermal_anomaly")).count()

        write_silver_delta(spark, df_silver, silver_path)

        print(f"Bronze rows read:       {bronze_count:,}")
        print(f"Silver rows written:    {silver_count:,}")
        print(f"Thermal anomalies flag: {anomaly_count:,}")
    finally:
        spark.stop()


if __name__ == "__main__":
    run_silver_pipeline()