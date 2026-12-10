
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO


# ====================================
# PROJECT CONFIGURATION
# ====================================

BASE_DIR = Path(__file__).resolve().parent

CAPTURE_DIR = BASE_DIR / "captures"
DETECTION_DIR = BASE_DIR / "detections"

LOG_FILE = BASE_DIR / "vision_log.csv"

MODEL_NAME = "yolo26n.pt"

CONFIDENCE_THRESHOLD = 0.35
IMAGE_SIZE = 320
SCAN_INTERVAL = 1.0

# ====================================
# INITIALIZATION
# ====================================

CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
DETECTION_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 50)
print("INDUSTRIAL MONITORING")
print("COMPUTER VISION SERVICE")
print("=" * 50)

print("[MODEL] Loading YOLO...")

model = YOLO(MODEL_NAME)

print("[MODEL] YOLO loaded successfully!")
print("[SYSTEM] Waiting for camera images...")


# ====================================
# CSV LOGGER
# ====================================

def save_detection_log(
    image_path,
    annotated_path,
    detections
):
    fields = [
        "timestamp",
        "image",
        "annotated_image",
        "person_detected",
        "person_count",
        "detection_count",
        "detected_classes",
        "max_confidence"
    ]

    names = [item["name"] for item in detections]

    persons = [
        item for item in detections
        if item["name"] == "person"
    ]

    confidence_values = [
        item["confidence"] for item in detections
    ]

    row = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "image": str(image_path.name),
        "annotated_image": str(annotated_path.name),
        "person_detected": len(persons) > 0,
        "person_count": len(persons),
        "detection_count": len(detections),
        "detected_classes": ";".join(sorted(set(names))),
        "max_confidence": (
            max(confidence_values)
            if confidence_values else 0
        )
    }

    file_exists = LOG_FILE.exists()

    with LOG_FILE.open(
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

        writer.writerow(row)


# ====================================
# PROCESS ONE IMAGE
# ====================================

def process_image(image_path):

    print("\n" + "-" * 50)

    print(f"[IMAGE] Processing: {image_path.name}")

    results = model.predict(
        source=str(image_path),
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        device="cpu",
        verbose=False
    )

    result = results[0]

    detections = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls.item())

            confidence = float(box.conf.item())

            class_name = result.names[class_id]

            detections.append({
                "name": class_name,
                "confidence": round(confidence, 4)
            })

    # Create annotated image
    annotated_image = result.plot()

    annotated_path = DETECTION_DIR / (
        image_path.stem + "_annotated.jpg"
    )

    saved = cv2.imwrite(
        str(annotated_path),
        annotated_image
    )

    if not saved:
        raise RuntimeError(
            "Failed to save annotated image"
        )

    # Count detected persons
    person_count = sum(
        item["name"] == "person"
        for item in detections
    )

    print(f"[RESULT] Total objects: {len(detections)}")
    print(f"[RESULT] Person count: {person_count}")

    if person_count > 0:
        print("[ALERT] PERSON DETECTED")
    else:
        print("[INFO] No person detected")

    for item in detections:
        print(
            f" - {item['name']}: "
            f"{item['confidence']:.2%}"
        )

    print(
        f"[SAVED] {annotated_path}"
    )

    save_detection_log(
        image_path,
        annotated_path,
        detections
    )


# ====================================
# MAIN LOOP
# ====================================

def main():

    processed_images = set()

    while True:

        try:
            images = sorted(
                CAPTURE_DIR.glob("*.jpg"),
                key=lambda p: p.stat().st_mtime
            )

            for image_path in images:

                if image_path in processed_images:
                    continue

                try:
                    process_image(image_path)

                    processed_images.add(image_path)

                except Exception as error:
                    print(
                        f"[ERROR] {image_path.name}: {error}"
                    )

                    # Avoid retrying a permanently
                    # unreadable image continuously.
                    processed_images.add(image_path)

            time.sleep(SCAN_INTERVAL)

        except KeyboardInterrupt:
            print("\n[SYSTEM] Vision service stopped.")
            break


if __name__ == "__main__":
    main()
