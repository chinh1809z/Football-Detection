import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Football Player and Ball Detection"
    )

    parser.add_argument("--weights",
        type=str,
        default="runs/detect/train-3/weights/best.pt",
        help="Path to model weights"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="test_videos/siu.mp4",
        help="Input video path"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold"
    )
    parser.add_argument(
        "--project",
        type=str,
        default="outputs",
        help="Output directory"
    )
    parser.add_argument(
        "--name",
        type=str,
        default="videos",
        help="Output experiment name"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if not Path(args.weights).is_file():
        raise FileNotFoundError(f"Model not found: {args.weights}")

    if not Path(args.source).is_file():
        raise FileNotFoundError(f"Video not found: {args.source}")

    model = YOLO(args.weights)

    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        save=True,
        project=args.project,
        name=args.name,
        show_labels=True,
        show_conf=True,
        line_width=2
    )


if __name__ == "__main__":
    main()
