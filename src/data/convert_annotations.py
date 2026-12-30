import json
import configparser
import shutil
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_ROOT = PROJECT_ROOT / "datasets" / "raw"
IMAGE_OUTPUT = PROJECT_ROOT / "datasets" / "processed" / "images"
LABEL_OUTPUT = PROJECT_ROOT / "datasets" / "processed" / "labels"

SPLIT_FILE = PROJECT_ROOT / "configs" / "sequence_split.json"


CLASS_MAP = {
    "player team left": 0,
    "player team right": 0,
    "goalkeepers team left": 0,
    "goalkeeper team right": 0,
    "ball": 1
}


def create_output_dirs(mode):
    (IMAGE_OUTPUT / mode).mkdir(parents=True, exist_ok=True)
    (LABEL_OUTPUT / mode).mkdir(parents=True, exist_ok=True)


def load_splits():
    with open(SPLIT_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def get_image_size(seqinfo_path):
    config = configparser.ConfigParser()
    config.read(seqinfo_path)

    img_width = int(config["Sequence"]["imWidth"])
    img_height = int(config["Sequence"]["imHeight"])

    return img_width, img_height


def load_tracklet_classes(gameinfo_path):
    classes = {}

    with open(gameinfo_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line.startswith("trackletID_"):
                continue

            key, value = line.split("=", 1)
            track_id = int(key.replace("trackletID_", ""))
            object_type = value.split(";")[0].strip()

            if object_type in CLASS_MAP:
                classes[track_id] = CLASS_MAP[object_type]

    return classes


def load_annotations(gt_path, track_classes):
    annotations = {}

    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            data = line.strip().split(",")

            if len(data) < 6:
                continue

            frame_id = int(data[0])
            track_id = int(data[1])

            if track_id not in track_classes:
                continue

            x_min, y_min, width, height = map(float, data[2:6])

            if width <= 0 or height <= 0:
                continue

            class_id = track_classes[track_id]

            annotations.setdefault(frame_id, []).append(
                (class_id, x_min, y_min, width, height)
            )

    return annotations


def convert_bbox_to_yolo(
    class_id, x_min, y_min, width, height, img_width, img_height
):
    x_max = x_min + width
    y_max = y_min + height

    x_min = max(0, min(x_min, img_width))
    y_min = max(0, min(y_min, img_height))
    x_max = max(0, min(x_max, img_width))
    y_max = max(0, min(y_max, img_height))

    width = x_max - x_min
    height = y_max - y_min

    if width <= 0 or height <= 0:
        return None

    x_center = (x_min + width / 2) / img_width
    y_center = (y_min + height / 2) / img_height

    width /= img_width
    height /= img_height

    return class_id, x_center, y_center, width, height


def process_sequence(sequence_name, source_mode, output_mode):
    sequence_path = RAW_ROOT / source_mode / sequence_name

    img_dir = sequence_path / "img1"
    gt_path = sequence_path / "gt" / "gt.txt"
    gameinfo_path = sequence_path / "gameinfo.ini"
    seqinfo_path = sequence_path / "seqinfo.ini"

    required_files = [gt_path, gameinfo_path, seqinfo_path]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")

    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {img_dir}")

    img_width, img_height = get_image_size(seqinfo_path)

    track_classes = load_tracklet_classes(gameinfo_path)
    annotations = load_annotations(gt_path, track_classes)

    image_output_dir = IMAGE_OUTPUT / output_mode
    label_output_dir = LABEL_OUTPUT / output_mode

    image_files = sorted(
        p for p in img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    processed_count = 0

    for image_path in image_files:
        frame_id = int(image_path.stem)

        # Sample one frame every five frames
        if (frame_id - 1) % 5 != 0:
            continue

        annotation = annotations.get(frame_id, [])

        yolo_labels = []

        for label in annotation:
            class_id, x_min, y_min, width, height = label

            yolo_label = convert_bbox_to_yolo(
                class_id,
                x_min,
                y_min,
                width,
                height,
                img_width,
                img_height
            )

            if yolo_label is None:
                continue

            class_id, x_center, y_center, width, height = yolo_label

            yolo_labels.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} "
                f"{width:.6f} {height:.6f}"
            )

        new_filename = f"{sequence_name}_{frame_id:06d}"

        # Copy image while preserving its original extension
        shutil.copyfile(
            image_path,
            image_output_dir / f"{new_filename}{image_path.suffix.lower()}"
        )

        # Save YOLO annotation
        label_path = label_output_dir / f"{new_filename}.txt"

        with open(label_path, "w", encoding="utf-8") as f:
            for yolo_label in yolo_labels:
                f.write(yolo_label + "\n")

        processed_count += 1

    print(
        f"Processed {sequence_name} ({output_mode}): "
        f"{processed_count} images"
    )


def main():
    splits = load_splits()

    # Process training sequences
    create_output_dirs("train")

    for sequence_name in splits["train"]:
        process_sequence(sequence_name, "train", "train")

    # Process validation sequences
    create_output_dirs("val")

    for sequence_name in splits["val"]:
        process_sequence(sequence_name, "train", "val")

    # Process the first 10 test sequences
    test_root = RAW_ROOT / "test"

    if not test_root.is_dir():
        raise FileNotFoundError(
            f"Test dataset directory not found: {test_root}"
        )

    test_sequences = sorted(
        path.name for path in test_root.iterdir()
        if path.is_dir() and path.name.startswith("SNMOT-")
    )[:10]

    if not test_sequences:
        raise ValueError("No test sequences found.")

    create_output_dirs("test")

    for sequence_name in test_sequences:
        process_sequence(sequence_name, "test", "test")

    print("\nDataset conversion completed!")
    print(f"Train sequences: {len(splits['train'])}")
    print(f"Validation sequences: {len(splits['val'])}")
    print(f"Test sequences: {len(test_sequences)}")
    print(f"Test sequence range: {test_sequences[0]} - {test_sequences[-1]}")


if __name__ == "__main__":
    main()
