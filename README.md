# Hybrid Fleet Telemetry Pipeline (PySpark & Delta Lake)

![CI Status](https://github.com/Mirisoto/hybrid-fleet-telemetry-pyspark/actions/workflows/ci.yml/badge.svg)

End-to-end **Medallion Architecture (Bronze → Silver → Gold)** data engineering pipeline built with **PySpark** and **Delta Lake** to process hybrid vehicle fleet telemetry, detect battery thermal anomalies using statistical methods, and generate predictive maintenance alerts.

---

## Architecture Overview

```text
Synthetic Telemetry Generator (Python / NumPy)
                     │
                     ▼
        [ Bronze Layer: Raw CSV ]
  (204,000 rows: duplicates, nulls, sensor faults)
                     │
                     ▼
   [ Silver Layer: PySpark + Delta Lake ]
  • Strict schema enforcement (StructType)
  • Deduplication via Window Functions
  • Out-of-range & null filtering
  • Per-vehicle Z-score thermal anomaly detection
  • Partitioned by event_date + Idempotent MERGE (upsert)
                     │
                     ▼
    [ Gold Layer: Business Delta Tables ]
  • gold_fleet_daily_kpis (EV mode %, speed, SoC, fuel)
  • gold_battery_health_alerts (CRITICAL / WARNING / HEALTHY)
```

---

## Tech Stack
- **Processing Engine:** Apache Spark (`PySpark 3.5.1`)
- **Storage Format:** `Delta Lake 3.2.0` (ACID transactions, schema enforcement, idempotent `MERGE`)
- **Data Generation:** `Python` & `NumPy`
- **Testing:** `pytest`
- **CI/CD:** `GitHub Actions` (automated unit tests & full pipeline execution on every push)

---

## Key Engineering Highlights
- **Idempotency:** The Silver layer uses Delta Lake `MERGE` (upsert) on `event_id`, ensuring re-runs never create duplicate records.
- **Statistical Anomaly Detection:** Uses PySpark Window Functions to compute per-vehicle temperature mean ($\mu$) and standard deviation ($\sigma$), flagging readings with $z > 3.0$ or $\ge 60^\circ\text{C}$ without collapsing row granularity.
- **Automotive Domain Logic:** Models realistic hybrid powertrain behavior (EV mode vs. ICE engagement based on speed and State of Charge) and OBD-II fault code `P0A80` tracking for predictive maintenance.
- **Automated Quality Gates:** Unit tests validate deduplication, sensor range filtering, thermal anomaly flagging, and `CRITICAL` alert classification.

---

## Project Structure

```text
hybrid-fleet-telemetry-pyspark/
├── .github/workflows/
│   └── ci.yml                  # GitHub Actions CI/CD workflow
├── src/
│   ├── generate_telemetry.py   # Bronze: synthetic fleet telemetry generator
│   ├── transform_silver.py     # Silver: PySpark cleaning, Z-score & Delta MERGE
│   └── transform_gold.py       # Gold: daily KPIs & predictive maintenance alerts
├── tests/
│   └── test_transformations.py # Pytest unit tests for Silver & Gold logic
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## How to Run Locally

```bash
# 1. Create and activate virtual environment (requires Java 17)
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Run unit tests
pytest -v

# 3. Execute the full Medallion pipeline
python src/generate_telemetry.py
python src/transform_silver.py
python src/transform_gold.py
```