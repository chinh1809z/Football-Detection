from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("runs/detect/train/weights/best.pt")

    model.predict(
        source = "test_images/football.jpg",
        imgsz = 640,
        conf = 0.25,
        save = True,
        project = "outputs/images"
    )