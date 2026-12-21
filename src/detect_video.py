from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("runs/detect/train-3/weights/best.pt")

    model.predict(
        source = "test_videos/siu.mp4",
        imgsz = 640,
        conf = 0.25,
        save = True,
        project = "outputs",
        name = "videos",
        show_labels=True,
        show_conf=True,
        line_width=2
    )