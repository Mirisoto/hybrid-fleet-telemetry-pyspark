import csv
import os
from datetime import datetime, timedelta
import numpy as np


def generate_bronze_telemetry(
    output_path: str = "data/bronze/telemetry_raw.csv",
    num_rows: int = 200_000,
    seed: int = 42,
) -> None:
    """Generate synthetic hybrid vehicle fleet telemetry with realistic sensor issues."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    num_vehicles = 50
    vehicle_ids = [f"HYB-{i:03d}" for i in range(1, num_vehicles + 1)]
    faulty_vehicles = {"HYB-007", "HYB-019", "HYB-042"}

    start_time = datetime(2026, 12, 10, 0, 0, 0)
    seconds_in_7_days = 7 * 24 * 3600

    chosen_vehicles = rng.choice(vehicle_ids, size=num_rows)
    random_offsets = rng.integers(0, seconds_in_7_days, size=num_rows)

    # Normal operating distributions for hybrid powertrains
    soc_pct = np.round(rng.uniform(15.0, 95.0, size=num_rows), 2)
    speed_kmh = np.round(np.clip(rng.normal(55.0, 28.0, size=num_rows), 0.0, 140.0), 2)
    battery_temp_c = np.round(rng.normal(32.0, 5.0, size=num_rows), 2)

    # EV mode when speed < 45 km/h and SoC > 25%: ICE engine off (0 RPM, 0 fuel)
    ev_mode = (speed_kmh < 45.0) & (soc_pct > 25.0)
    engine_rpm = np.where(
        ev_mode,
        0,
        rng.integers(1200, 4200, size=num_rows),
    )
    fuel_rate_lph = np.where(
        ev_mode,
        0.0,
        np.round(rng.uniform(3.5, 11.5, size=num_rows), 2),
    )

    rows = []
    for i in range(num_rows):
        v_id = str(chosen_vehicles[i])
        ts = (start_time + timedelta(seconds=int(random_offsets[i]))).isoformat()
        event_id = f"EVT-{i:07d}"

        temp = float(battery_temp_c[i])
        soc = float(soc_pct[i])
        rpm = int(engine_rpm[i])
        speed = float(speed_kmh[i])
        fuel = float(fuel_rate_lph[i])
        error_code = ""

        # Inject realistic thermal spikes on specific faulty vehicles (for anomaly detection)
        if v_id in faulty_vehicles and rng.random() < 0.04:
            temp = round(float(rng.uniform(62.0, 88.0)), 2)
            error_code = "P0A80"  # Hybrid Battery Pack Deterioration / Overtemp

        # Inject corrupted out-of-range sensor readings (~0.5%)
        if rng.random() < 0.005:
            soc = round(float(rng.choice([-15.0, 135.0])), 2)

        # Inject missing values (~1%)
        temp_str = "" if rng.random() < 0.01 else f"{temp}"
        soc_str = "" if rng.random() < 0.005 else f"{soc}"

        rows.append([
            event_id, v_id, ts, temp_str, soc_str, rpm, speed, fuel, error_code
        ])

    # Inject ~2% duplicate records to test Silver deduplication
    num_duplicates = int(num_rows * 0.02)
    dup_indices = rng.choice(num_rows, size=num_duplicates, replace=False)
    for idx in dup_indices:
        rows.append(rows[idx])

    header = [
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

    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Bronze telemetry generated: {len(rows):,} rows saved to {output_path}")


if __name__ == "__main__":
    generate_bronze_telemetry()