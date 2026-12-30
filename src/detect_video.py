import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(
        description="Football Player and Ball Detection"
    )

    parser.add_argument("--model", type=str, default="YOLO11s_1280", help="Model name")
    parser.add_argument("--source", type=str, default="test_videos/football.mp4", help="Input video path")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--project", type=str, default="outputs", help="Output directory")
    parser.add_argument("--name", type=str, default="videos", help="Output experiment name")

    return parser.parse_args()


def main():
    args = parse_args()

    project_root = Path(__file__).resolve().parent.parent

    weights = project_root / "runs" / "detect" / args.model / "weights" / "best.pt"
    source = project_root / args.source
    output_dir = project_root / args.project

    if not weights.is_file():
        raise FileNotFoundError(f"Model not found: {weights}")

    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")

    model = YOLO(str(weights))

    model.predict(
        source=str(source),
        imgsz=args.imgsz,
        conf=args.conf,
        save=True,
        project=str(output_dir),
        name=args.name,
        show_labels=True,
        show_conf=True,
        line_width=2
    )


if __name__ == "__main__":
    main()