
import csv
import json
import time

from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import requests

from ultralytics import YOLO


# ==================================================
# 1. DEVICE CONFIGURATION
# ==================================================

DEVKIT_URL = "http://192.168.10.13"
CAMERA_URL = "http://192.168.10.12/capture"

OPERATING_START = "08:00"
OPERATING_END = "17:00"

# True = testing siang hari
# False = mengikuti jadwal operasional sebenarnya
FORCE_OUTSIDE_HOURS_FOR_TEST = True 


# ==================================================
# 2. AI CONFIGURATION
# ==================================================

MODEL_NAME = "yolo26n.pt"

CONFIDENCE_THRESHOLD = 0.35
IMAGE_SIZE = 416
DEVICE = "cpu"


# ==================================================
# 3. SYSTEM CONFIGURATION
# ==================================================

POLL_INTERVAL = 0.25
SENSOR_LOG_INTERVAL = 5
CAPTURE_COOLDOWN = 15

HTTP_TIMEOUT = (5, 30)
CAMERA_MAX_RETRIES = 3

BASE_DIR = Path(__file__).resolve().parent

CAPTURE_DIR = BASE_DIR / "captures"
DETECTION_DIR = BASE_DIR / "detections"
LOG_DIR = BASE_DIR / "logs"

for directory in [
    CAPTURE_DIR,
    DETECTION_DIR,
    LOG_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# Menggunakan nama v2 agar CSV lama tidak tertimpa
SENSOR_LOG = LOG_DIR / "sensor_log_v2.csv"
EVENT_LOG = LOG_DIR / "event_log_v2.csv"

YOLO_FRAME_LOG = LOG_DIR / "yolo_frame_log_v2.csv"
YOLO_DETECTION_LOG = LOG_DIR / "yolo_detection_log_v2.csv"

session = requests.Session()


# ==================================================
# 4. LOAD YOLO MODEL
# ==================================================

print("=" * 55)
print("AI INDUSTRIAL MONITORING SYSTEM")
print("EVENT CORRELATION SERVICE")
print("=" * 55)

print("[AI] Loading YOLO model...")

model = YOLO(MODEL_NAME)

print("[AI] YOLO model loaded successfully.")


# ==================================================
# 5. TIME MANAGEMENT
# ==================================================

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

    if start < end:
        inside = start <= current < end
    else:
        inside = current >= start or current < end

    return not inside


# ==================================================
# 6. CSV LOGGER
# ==================================================

def append_csv(file_path, row):

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    file_exists = (
        file_path.exists()
        and file_path.stat().st_size > 0
    )

    with file_path.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(row.keys())
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def log_sensor(data, outside):

    row = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "temperature_c": data.get("temperature_c"),
        "humidity_pct": data.get("humidity_pct"),
        "motion": data.get("motion"),
        "pir_ready": data.get("pir_ready"),
        "outside_hours": outside,
        "motion_event_count": data.get("motion_event_count"),
        "motion_events_dropped": data.get("motion_events_dropped")
    }

    append_csv(SENSOR_LOG, row)


# ==================================================
# 7. GET SENSOR DATA FROM DEVKIT
# ==================================================

def get_sensor_data():

    response = session.get(
        f"{DEVKIT_URL}/data",
        timeout=HTTP_TIMEOUT
    )

    response.raise_for_status()

    data = response.json()

    required_fields = [
        "temperature_c",
        "humidity_pct",
        "motion",
        "pir_ready",
        "motion_event_pending",
        "motion_event_id",
        "motion_event_age_ms",
        "motion_event_count",
        "motion_events_dropped"
    ]

    for field in required_fields:

        if field not in data:
            raise ValueError(
                f"Missing sensor field: {field}"
            )

    if not isinstance(data["motion_event_pending"], bool):
        raise ValueError("Invalid event pending value")

    if not isinstance(data["motion"], bool):
        raise ValueError("Invalid PIR value")

    if not isinstance(data["pir_ready"], bool):
        raise ValueError("Invalid PIR readiness")

    return data


# ==================================================
# 8. ACKNOWLEDGE EVENT
# ==================================================

def acknowledge_event(event_id):

    response = session.get(
        f"{DEVKIT_URL}/ack",
        params={"event_id": event_id},
        timeout=HTTP_TIMEOUT
    )

    response.raise_for_status()

    result = response.json()

    if not result.get("acknowledged"):
        raise RuntimeError("Event ACK failed")

    print(
        f"[ACK] Event {event_id} acknowledged. "
        f"Remaining: {result.get('remaining')}"
    )


# ==================================================
# 9. CAPTURE IMAGE FROM ESP32-CAM
# Frame stays in RAM until YOLO decides.
# ==================================================

def capture_image():

    last_error = None

    for attempt in range(1, CAMERA_MAX_RETRIES + 1):

        try:

            print(
                f"[CAMERA] Capture attempt "
                f"{attempt}/{CAMERA_MAX_RETRIES}"
            )

            response = session.get(
                CAMERA_URL,
                timeout=HTTP_TIMEOUT,
                headers={
                    "Connection": "close",
                    "Cache-Control": "no-cache"
                }
            )

            response.raise_for_status()

            image_bytes = response.content

            # JPEG start marker
            if not image_bytes.startswith(b"\xff\xd8"):
                raise ValueError(
                    "Invalid JPEG start marker"
                )

            # JPEG end marker
            if not image_bytes.endswith(b"\xff\xd9"):
                raise ValueError(
                    "Incomplete JPEG: missing end marker"
                )

            # Validate expected image size if provided
            expected_size = response.headers.get(
                "X-Image-Size"
            )

            if expected_size is not None:

                if len(image_bytes) != int(expected_size):
                    raise ValueError(
                        f"Incomplete JPEG transfer: "
                        f"{len(image_bytes)}/{expected_size} bytes"
                    )

            image_array = np.frombuffer(
                image_bytes,
                dtype=np.uint8
            )

            frame = cv2.imdecode(
                image_array,
                cv2.IMREAD_COLOR
            )

            if frame is None:
                raise ValueError(
                    "OpenCV failed to decode JPEG"
                )

            print(
                f"[CAMERA] Received {len(image_bytes)} bytes"
            )

            print(
                f"[CAMERA] Resolution: "
                f"{frame.shape[1]}x{frame.shape[0]}"
            )

            return image_bytes, frame

        except (
            requests.RequestException,
            ValueError
        ) as error:

            last_error = error

            print(
                f"[CAMERA ERROR] Attempt {attempt}: {error}"
            )

            if attempt < CAMERA_MAX_RETRIES:
                time.sleep(2)

    raise RuntimeError(
        f"Camera capture failed after "
        f"{CAMERA_MAX_RETRIES} attempts: {last_error}"
    ) from last_error


# ==================================================
# 10. YOLO OBJECT DETECTION
# ==================================================

def detect_objects(frame):

    results = model.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    detections = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls.item())

            class_name = result.names[class_id]

            confidence = float(box.conf.item())

            x1, y1, x2, y2 = [
                round(float(value), 2)
                for value in box.xyxy[0].tolist()
            ]

            detections.append({
                "class": class_name,
                "confidence": round(confidence, 4),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            })

    persons = [
        item for item in detections
        if item["class"] == "person"
    ]

    person_count = len(persons)

    max_confidence = (
        max(item["confidence"] for item in persons)
        if persons else 0.0
    )

    return {
        "detections": detections,
        "person_detected": person_count > 0,
        "person_count": person_count,
        "max_person_confidence": max_confidence,
        "annotated": result.plot()
    }


# ==================================================
# 11. SAVE PERSON IMAGE
# Only called when person is detected.
# ==================================================

def save_person_image(
    image_bytes,
    vision_result,
    event_id
):

    timestamp = datetime.now().astimezone().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    filename = f"person_{event_id}_{timestamp}"

    original_path = CAPTURE_DIR / (
        filename + ".jpg"
    )

    annotated_path = DETECTION_DIR / (
        filename + "_annotated.jpg"
    )

    # Save original JPEG
    original_path.write_bytes(image_bytes)

    # Save YOLO annotated image
    success = cv2.imwrite(
        str(annotated_path),
        vision_result["annotated"]
    )

    if not success:

        raise RuntimeError(
            "Failed to save annotated image"
        )

    vision_result["annotated_path"] = str(
        annotated_path
    )

    print("[SAVE] Person detected.")

    print(f"[SAVE] Original: {original_path}")

    print(f"[SAVE] Annotated: {annotated_path}")

    return original_path, annotated_path


# ==================================================
# 12. YOLO DATA LOGGER
# One row per analyzed frame.
# One row per detected object.
# ==================================================

def save_yolo_logs(
    event_id,
    event_time,
    frame,
    vision_result,
    image_path=None
):

    detections = vision_result["detections"]

    height, width = frame.shape[:2]

    image_saved = image_path is not None

    image_name = (
        image_path.name
        if image_saved else ""
    )

    classes = sorted(
        set(item["class"] for item in detections)
    )

    # Frame log
    frame_row = {
        "timestamp": event_time.isoformat(),
        "event_id": event_id,
        "image_name": image_name,
        "image_width": width,
        "image_height": height,
        "object_count": len(detections),
        "person_count": vision_result["person_count"],
        "person_detected": vision_result["person_detected"],
        "max_person_confidence": vision_result[
            "max_person_confidence"
        ],
        "detected_classes": json.dumps(classes),
        "image_saved": image_saved,
        "annotated_path": vision_result.get(
            "annotated_path", ""
        )
    }

    append_csv(
        YOLO_FRAME_LOG,
        frame_row
    )

    # Object detection log
    for item in detections:

        detection_row = {
            "timestamp": event_time.isoformat(),
            "event_id": event_id,
            "image_name": image_name,
            "object_class": item["class"],
            "confidence": item["confidence"],
            "x1": item["x1"],
            "y1": item["y1"],
            "x2": item["x2"],
            "y2": item["y2"],
            "image_width": width,
            "image_height": height,
            "image_saved": image_saved
        }

        append_csv(
            YOLO_DETECTION_LOG,
            detection_row
        )

    print("[YOLO DATA] Frame log saved.")

    print(
        f"[YOLO DATA] {len(detections)} objects recorded."
    )


# ==================================================
# 13. EVENT CLASSIFICATION
# ==================================================

def classify_event(vision_result):

    if vision_result["person_detected"]:
        return "AFTER_HOURS_PERSON_DETECTED"

    return "AFTER_HOURS_MOTION_NO_PERSON"


# ==================================================
# 14. EVENT LOGGER
# ==================================================

def save_event(
    data,
    image_path,
    annotated_path,
    vision_result,
    status,
    event_id,
    event_time
):

    event = {
        "event_id": event_id,
        "timestamp": event_time.isoformat(),
        "event_type": status,
        "temperature_c": data.get("temperature_c"),
        "humidity_pct": data.get("humidity_pct"),
        "motion": data.get("motion"),
        "image_path": (
            str(image_path)
            if image_path else ""
        ),
        "annotated_path": (
            str(annotated_path)
            if annotated_path else ""
        ),
        "person_detected": vision_result[
            "person_detected"
        ],
        "person_count": vision_result["person_count"],
        "max_person_confidence": vision_result[
            "max_person_confidence"
        ],
        "detections": json.dumps(
            vision_result["detections"],
            ensure_ascii=False
        )
    }

    append_csv(
        EVENT_LOG,
        event
    )

    print("[EVENT] Event log saved.")


# ==================================================
# 15. MAIN EVENT CORRELATION
# ==================================================

def main():

    last_capture = 0
    last_sensor_log = 0

    print("[SYSTEM] Checking ESP32 DevKit...")

    health = session.get(
        f"{DEVKIT_URL}/health",
        timeout=HTTP_TIMEOUT
    )

    health.raise_for_status()

    print("[DEVKIT] Connected.")

    print("[CAMERA] Configured:", CAMERA_URL)

    print("[SYSTEM] Event correlation started.")

    print(
        "[TEST MODE]",
        "ON" if FORCE_OUTSIDE_HOURS_FOR_TEST else "OFF"
    )

    while True:

        try:

            # ----------------------------------
            # Read sensor data
            # ----------------------------------

            data = get_sensor_data()

            now = datetime.now().astimezone()

            outside_now = is_outside_operating_hours(now)

            # ----------------------------------
            # Periodic sensor logging
            # ----------------------------------

            if (
                time.monotonic() - last_sensor_log
                >= SENSOR_LOG_INTERVAL
            ):

                log_sensor(
                    data,
                    outside_now
                )

                last_sensor_log = time.monotonic()

                print(
                    f"[SENSOR] "
                    f"T={data['temperature_c']} C | "
                    f"H={data['humidity_pct']} % | "
                    f"PIR={data['motion']} | "
                    f"Pending={data['motion_event_count']}"
                )

            # ----------------------------------
            # Wait for PIR warm-up
            # ----------------------------------

            if not data["pir_ready"]:

                time.sleep(POLL_INTERVAL)
                continue

            # ----------------------------------
            # Check event queue
            # ----------------------------------

            if not data["motion_event_pending"]:

                time.sleep(POLL_INTERVAL)
                continue

            event_id = int(
                data["motion_event_id"]
            )

            event_age_ms = int(
                data["motion_event_age_ms"]
            )

            event_time = now - timedelta(
                milliseconds=event_age_ms
            )

            event_outside = is_outside_operating_hours(
                event_time
            )

            print("\n" + "=" * 55)

            print(f"[EVENT] ID: {event_id}")

            print(
                f"[EVENT] Time: {event_time.isoformat()}"
            )

            print(
                f"[EVENT] Outside hours: {event_outside}"
            )

            print(
                f"[EVENT] Pending queue: "
                f"{data['motion_event_count']}"
            )

            # ----------------------------------
            # Ignore events during operating hours
            # ----------------------------------

            if not event_outside:

                ignored_event = {
                    "event_id": event_id,
                    "timestamp": event_time.isoformat(),
                    "event_type": "OPERATING_HOURS_MOTION_IGNORED",
                    "temperature_c": data.get("temperature_c"),
                    "humidity_pct": data.get("humidity_pct"),
                    "motion": data.get("motion"),
                    "image_path": "",
                    "annotated_path": "",
                    "person_detected": "",
                    "person_count": "",
                    "max_person_confidence": "",
                    "detections": ""
                }

                append_csv(
                    EVENT_LOG,
                    ignored_event
                )

                acknowledge_event(event_id)

                time.sleep(POLL_INTERVAL)
                continue

            # ----------------------------------
            # Cooldown control
            # ----------------------------------

            if (
                time.monotonic() - last_capture
                < CAPTURE_COOLDOWN
            ):

                time.sleep(POLL_INTERVAL)
                continue

            last_capture = time.monotonic()

            # ----------------------------------
            # Event processing
            # ----------------------------------

            image_bytes = None
            frame = None

            image_path = None
            annotated_path = None

            vision_result = None

            try:

                # 1. Capture temporary image
                print("[CAMERA] Requesting image...")

                image_bytes, frame = capture_image()

                # 2. Run YOLO
                print("[AI] Running YOLO...")

                vision_result = detect_objects(frame)

                print(
                    f"[AI] Person count: "
                    f"{vision_result['person_count']}"
                )

                print(
                    f"[AI] Max confidence: "
                    f"{vision_result['max_person_confidence']:.2%}"
                )

                # 3. Save image ONLY if person detected
                if vision_result["person_detected"]:

                    image_path, annotated_path = save_person_image(
                        image_bytes,
                        vision_result,
                        event_id
                    )

                    status = "AFTER_HOURS_PERSON_DETECTED"

                    print(
                        "[EVENT] Person detected. Photo saved."
                    )

                else:

                    status = "AFTER_HOURS_MOTION_NO_PERSON"

                    print(
                        "[EVENT] No person detected."
                    )

                    print(
                        "[EVENT] Temporary image discarded."
                    )

                # 4. Save YOLO frame and object data
                save_yolo_logs(
                    event_id,
                    event_time,
                    frame,
                    vision_result,
                    image_path
                )

                # 5. Save event
                save_event(
                    data,
                    image_path,
                    annotated_path,
                    vision_result,
                    status,
                    event_id,
                    event_time
                )

                # 6. ACK only after successful processing
                acknowledge_event(event_id)

                print(f"[EVENT RESULT] {status}")
    
            except Exception as error:

                print(
                    f"[PROCESS ERROR] {type(error).__name__}: {error}"
                )

                print(
                    "[RETRY] Event remains in ESP32 queue."
                )

                time.sleep(2)

                continue

            finally:

                # Release temporary RAM references
                image_bytes = None
                frame = None
                vision_result = None

            print("=" * 55)

        except requests.RequestException as error:

            print(
                f"[NETWORK ERROR] {type(error).__name__}: {error}"
            )

            time.sleep(2)

        except (ValueError, KeyError, TypeError) as error:

            print(
                f"[DATA ERROR] {type(error).__name__}: {error}"
            )

            time.sleep(2)

        except Exception as error:

            print(
                f"[SYSTEM ERROR] {type(error).__name__}: {error}"
            )

            time.sleep(2)


# ==================================================
# ENTRY POINT
# ==================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\n[SYSTEM] Event correlation stopped.")
