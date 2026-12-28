import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Football Player and Ball Detection - Training"
    )

    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Path to model weights")
    parser.add_argument("--data", type=str, default="configs/data.yaml", help="Path to dataset config")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="Device for training")

    return parser.parse_args()


def main():
    args = parse_args()

    project_root = Path(__file__).resolve().parent.parent

    model_path = project_root / args.model
    data_path = project_root / args.data

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")

    model = YOLO(str(model_path))

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device
    )


if __name__ == "__main__":
    main()