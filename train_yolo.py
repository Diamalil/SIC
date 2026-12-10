
from ultralytics import YOLO


def main():

    print("=" * 50)
    print("INDUSTRIAL MONITORING")
    print("CUSTOM YOLO TRAINING")
    print("=" * 50)

    # Load pretrained YOLO26 nano
    model = YOLO("yolo26n.pt")

    # Train on our annotated dataset
    results = model.train(
        data="datasets/person_detection/data.yaml",

        epochs=30,
        imgsz=416,
        batch=4,

        device="cpu",
        workers=0,

        project="runs/industrial_person",
        name="person_v1",

        patience=8,
        plots=True,
        save=True
    )

    print("\nTraining completed!")

    print(
        "Best model:",
        "runs/industrial_person/person_v1/weights/best.pt"
    )


if __name__ == "__main__":
    main()
