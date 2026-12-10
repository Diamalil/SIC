
import csv
import time
import math

from collections import deque
from datetime import datetime
from pathlib import Path

import requests


# ==========================================
# CONFIGURATION
# ==========================================

DEVKIT_URL = "http://192.168.10.83"

SAMPLE_INTERVAL = 5

TARGET_TOTAL_SAMPLES = 300

TEMPERATURE_WINDOW = 5

HTTP_TIMEOUT = (3, 5)


# ==========================================
# DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets"

DATASET_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATASET_FILE = (
    DATASET_DIR / "temperature_dataset.csv"
)


# ==========================================
# HTTP SESSION
# ==========================================

session = requests.Session()


# ==========================================
# DATASET FEATURES
# ==========================================

temperature_history = deque(
    maxlen=TEMPERATURE_WINDOW
)

previous_temperature = None


# ==========================================
# COUNT EXISTING DATA
# ==========================================

def count_existing_samples():

    if not DATASET_FILE.exists():
        return 0

    with DATASET_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        return sum(1 for _ in reader)


# ==========================================
# CONNECT TO ESP32
# ==========================================

def check_connection():

    response = session.get(
        f"{DEVKIT_URL}/health",
        timeout=HTTP_TIMEOUT
    )

    response.raise_for_status()

    result = response.json()

    if result.get("status") != "ESP32_DEVKIT_ONLINE":
        raise RuntimeError("Unexpected ESP32 response")

    print("[ESP32] Connected successfully.")


# ==========================================
# READ SENSOR
# ==========================================

def read_sensor():

    response = session.get(
        f"{DEVKIT_URL}/data",
        timeout=HTTP_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    temperature = data.get("temperature_c")
    humidity = data.get("humidity_pct")

    if temperature is None or humidity is None:
        raise ValueError("Invalid DHT11 reading")

    temperature = float(temperature)
    humidity = float(humidity)

    if not math.isfinite(temperature):
        raise ValueError("Invalid temperature value")

    if not math.isfinite(humidity):
        raise ValueError("Invalid humidity value")

    # DHT11 nominal operating measurement range
    if not 0 <= temperature <= 50:
        raise ValueError("Temperature outside DHT11 range")

    if not 20 <= humidity <= 90:
        raise ValueError("Humidity outside DHT11 range")

    return temperature, humidity


# ==========================================
# GENERATE TEMPERATURE FEATURES
# ==========================================

def generate_features(temperature):

    global previous_temperature

    # Add latest measurement
    temperature_history.append(temperature)

    # Rolling average
    temperature_average = (
        sum(temperature_history)
        / len(temperature_history)
    )

    # Temperature change from previous sample
    if previous_temperature is None:
        temperature_change = 0.0
    else:
        temperature_change = (
            temperature - previous_temperature
        )

    previous_temperature = temperature

    return temperature_average, temperature_change


# ==========================================
# SAVE DATASET
# ==========================================

def save_sample(
    sample_id,
    temperature,
    humidity,
    temperature_average,
    temperature_change
):

    row = {
        "sample_id": sample_id,

        "timestamp": datetime.now()
        .astimezone()
        .isoformat(timespec="seconds"),

        "temperature_c": temperature,

        "temperature_avg_5": round(
            temperature_average, 2
        ),

        "temperature_change_c": round(
            temperature_change, 2
        ),

        "humidity_pct": humidity,

        # Label will be added after
        # environmental criteria are established.
        "label": ""
    }

    file_exists = DATASET_FILE.exists()

    with DATASET_FILE.open(
        "a",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        fields = [
            "sample_id",
            "timestamp",
            "temperature_c",
            "temperature_avg_5",
            "temperature_change_c",
            "humidity_pct",
            "label"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        if not file_exists or DATASET_FILE.stat().st_size == 0:
            writer.writeheader()

        writer.writerow(row)

        file.flush()


# ==========================================
# MAIN COLLECTOR
# ==========================================

def main():

    print("=" * 55)
    print("INDUSTRIAL MONITORING SYSTEM")
    print("DHT11 DATASET COLLECTOR")
    print("=" * 55)

    existing_samples = count_existing_samples()

    print(f"[DATASET] Existing samples: {existing_samples}")
    print(f"[DATASET] Target samples: {TARGET_TOTAL_SAMPLES}")

    if existing_samples >= TARGET_TOTAL_SAMPLES:

        print("[DATASET] Target already reached.")
        return

    check_connection()

    sample_id = existing_samples + 1

    print("[COLLECTOR] Starting...")
    print("[COLLECTOR] Press CTRL+C to stop.\n")

    try:

        while sample_id <= TARGET_TOTAL_SAMPLES:

            cycle_start = time.monotonic()

            try:

                # Read actual DHT11 measurements
                temperature, humidity = read_sensor()

                # Generate temperature features
                average, change = generate_features(
                    temperature
                )

                # Save CSV
                save_sample(
                    sample_id,
                    temperature,
                    humidity,
                    average,
                    change
                )

                progress = (
                    sample_id / TARGET_TOTAL_SAMPLES
                ) * 100

                print("-" * 45)

                print(f"Sample ID       : {sample_id}")

                print(
                    f"Temperature     : {temperature:.1f} C"
                )

                print(
                    f"Temperature Avg : {average:.2f} C"
                )

                print(
                    f"Temperature Change: {change:+.2f} C"
                )

                print(
                    f"Humidity        : {humidity:.1f} %"
                )

                print(
                    f"Progress        : {progress:.1f}%"
                )

                sample_id += 1

            except requests.RequestException as error:

                print(f"[NETWORK ERROR] {error}")

            except (ValueError, TypeError) as error:

                print(f"[SENSOR ERROR] {error}")

            elapsed = time.monotonic() - cycle_start

            remaining = max(
                0,
                SAMPLE_INTERVAL - elapsed
            )

            time.sleep(remaining)

    except KeyboardInterrupt:

        print("\n[COLLECTOR] Stopped by user.")

    collected = count_existing_samples()

    print("\n" + "=" * 55)

    print(f"[DATASET] Total samples: {collected}")

    print(f"[DATASET] File: {DATASET_FILE}")

    print("[COLLECTOR] Finished.")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
