from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo11n.pt")

    # Training
    model.train(
        data = "configs/data.yaml",
        epochs = 50,
        imgsz = 640,
        batch = 8,
        device = 0,
    )
