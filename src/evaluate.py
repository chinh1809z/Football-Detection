from ultralytics import YOLO


def main():
    model = YOLO("runs/detect/YOLO11s_1280/weights/best.pt")

    metrics = model.val(
        data="configs/data.yaml",
        split="test",
        imgsz=1280,
        batch=1,
        device=0,
        plots=True,
    )

    print("\n===== TEST RESULTS =====")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
