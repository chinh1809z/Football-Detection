from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("runs/detect/train/weights/best.pt")

    model.predict(
        source = "test_videos/football.mp4",
        imgsz = 640,
        conf = 0.25,
        save = True,
        project="outputs/videos",
        name = "football",
        exist_ok=True
    )