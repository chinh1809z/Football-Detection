from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo11s.pt")

    # Training
    model.train(
        data = "configs/data.yaml",
        epochs = 50,
        imgsz = 1280,
        batch = 4,
        device = 0,
    )
