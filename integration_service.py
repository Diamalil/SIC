
import csv
import time
from datetime import datetime
from pathlib import Path

import requests


# ==========================================
# DEVICE CONFIGURATION
# ==========================================

DEVKIT_URL = "http://192.168.10.83"
CAMERA_URL = "http://192.168.10.63/capture"

# ==========================================
# OPERATING HOURS
# ==========================================

OPERATING_START = "08:00"
OPERATING_END = "17:00"

# Hanya untuk tes kamera.
# Ubah ke True agar waktu sekarang dianggap
# berada di luar jam operasional.
FORCE_OUTSIDE_HOURS_FOR_TEST = False

# ==========================================
# SYSTEM CONFIGURATION
# ==========================================

POLL_INTERVAL = 2.5
CAPTURE_COOLDOWN = 15

CAPTURE_DIR = Path("captures")
SENSOR_LOG = Path("sensor_log.csv")
EVENT_LOG = Path("event_log.csv")

TIMEOUT = (3, 10)

session = requests.Session()


# ==========================================
# TIME MANAGEMENT
# ==========================================

def is_outside_operating_hours(now):
    if FORCE_OUTSIDE_HOURS_FOR_TEST:
        return True

    start = datetime.strptime(
        OPERATING_START, "%H:%M"
    ).time()

    end = datetime.strptime(
        OPERATING_END, "%H:%M"
    ).time()

    current = now.time()

    if start == end:
        raise ValueError(
            "Operating start and end cannot be equal"
        )

    # Jadwal normal, misalnya 08:00 - 17:00
    if start < end:
        inside = start <= current < end

    # Jadwal melewati tengah malam
    else:
        inside = current >= start or current < end

    return not inside


# ==========================================
# CSV LOGGER
# ==========================================

def append_csv(path, fields, data):
    file_exists = path.exists()

    with path.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(data)


def log_sensor(data, outside):
    fields = [
        "timestamp",
        "temperature_c",
        "humidity_pct",
        "motion",
        "pir_ready",
        "outside_operating_hours",
        "label"
    ]

    row = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "temperature_c": data.get("temperature_c"),
        "humidity_pct": data.get("humidity_pct"),
        "motion": data.get("motion"),
        "pir_ready": data.get("pir_ready"),
        "outside_operating_hours": outside,
        "label": ""
    }

    append_csv(SENSOR_LOG, fields, row)


# ==========================================
# READ ESP32 DEVKIT
# ==========================================

def get_sensor_data():
    response = session.get(
        f"{DEVKIT_URL}/data",
        timeout=TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    required = [
        "temperature_c",
        "humidity_pct",
        "motion",
        "pir_ready"
    ]

    for key in required:
        if key not in data:
            raise ValueError(
                f"Missing sensor field: {key}"
            )

    if not isinstance(data["motion"], bool):
        raise ValueError("Invalid PIR response")

    if not isinstance(data["pir_ready"], bool):
        raise ValueError("Invalid PIR ready status")

    return data


# ==========================================
# CAPTURE ESP32-CAM
# ==========================================

def capture_camera():
    CAPTURE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    response = session.get(
        CAMERA_URL,
        timeout=TIMEOUT
    )

    response.raise_for_status()

    image_data = response.content

    # Check JPEG signature
    if not image_data.startswith(b"\xff\xd8"):
        raise ValueError(
            "Camera did not return a valid JPEG image. "
            f"Content-Type: {response.headers.get('Content-Type')}"
        )

    timestamp = datetime.now().astimezone().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    image_path = CAPTURE_DIR / (
        f"incident_{timestamp}.jpg"
    )

    image_path.write_bytes(image_data)

    return image_path


# ==========================================
# EVENT LOGGER
# ==========================================

def log_event(data, image_path, status, message=""):
    fields = [
        "timestamp",
        "temperature_c",
        "humidity_pct",
        "motion",
        "image_path",
        "capture_status",
        "message"
    ]

    row = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "temperature_c": data.get("temperature_c"),
        "humidity_pct": data.get("humidity_pct"),
        "motion": data.get("motion"),
        "image_path": str(image_path) if image_path else "",
        "capture_status": status,
        "message": message
    }

    append_csv(EVENT_LOG, fields, row)


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    print("=" * 50)
    print("AI INDUSTRIAL MONITORING SYSTEM")
    print("PYTHON INTEGRATION SERVICE")
    print("=" * 50)

    print(f"DevKit : {DEVKIT_URL}")
    print(f"Camera : {CAMERA_URL}")

    print(
        f"Operating hours: "
        f"{OPERATING_START} - {OPERATING_END}"
    )

    print("Starting integration service...")

    previous_motion = None
    last_capture = 0

    last_status_print = 0

    while True:

        try:
            # 1. Get sensor data
            data = get_sensor_data()

            now = datetime.now().astimezone()

            outside = is_outside_operating_hours(now)

            motion = data["motion"]
            pir_ready = data["pir_ready"]

            # 2. Save sensor history
            log_sensor(data, outside)

            # 3. Show current status
            if time.monotonic() - last_status_print >= 5:

                print("-" * 50)

                print(
                    f"Time        : {now.strftime('%H:%M:%S')}"
                )

                print(
                    f"Temperature : {data['temperature_c']} C"
                )

                print(
                    f"Humidity    : {data['humidity_pct']} %"
                )

                print(
                    f"Motion      : {motion}"
                )

                print(
                    f"PIR Ready   : {pir_ready}"
                )

                print(
                    f"Outside     : {outside}"
                )

                last_status_print = time.monotonic()

            # 4. Wait for PIR warm-up before
            #    detecting a fresh motion event.
            if not pir_ready:
                previous_motion = None

            else:
                rising_edge = (
                    previous_motion is False and motion
                )

                cooldown_finished = (
                    time.monotonic() - last_capture
                    >= CAPTURE_COOLDOWN
                )

                # 5. Trigger camera only when:
                #    - PIR detects new movement
                #    - PIR is ready
                #    - Outside operating hours
                #    - Cooldown has finished

                if (
                    rising_edge
                    and outside
                    and cooldown_finished
                ):

                    print("\n[ALERT] Motion detected outside operating hours!")

                    print("[CAMERA] Requesting image...")

                    last_capture = time.monotonic()

                    try:
                        image_path = capture_camera()

                        print(
                            f"[CAMERA] Image saved: {image_path}"
                        )

                        log_event(
                            data,
                            image_path,
                            "SUCCESS"
                        )

                    except Exception as error:

                        print(
                            f"[CAMERA ERROR] {error}"
                        )

                        log_event(
                            data,
                            None,
                            "FAILED",
                            str(error)
                        )

                previous_motion = motion

        except requests.RequestException as error:

            print(
                f"[NETWORK ERROR] {error}"
            )

        except (ValueError, KeyError) as error:

            print(
                f"[DATA ERROR] {error}"
            )

        except Exception as error:

            print(
                f"[SYSTEM ERROR] {error}"
            )

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print("\nIntegration service stopped.")
