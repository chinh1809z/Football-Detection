import json
import configparser
import os
import shutil

RAW_DATASET = "../../datasets/raw/train"
IMAGE_OUTPUT = "../../datasets/processed/images"
LABEL_OUTPUT = "../../datasets/processed/labels"

CLASS_MAP = {
    "player team left": 0,
    "player team right": 0,
    "goalkeepers team left": 0,
    "goalkeeper team right": 0,
    "ball": 1
}

def create_output_dirs(mode):
    os.makedirs(os.path.join(IMAGE_OUTPUT, mode), exist_ok=True)
    os.makedirs(os.path.join(LABEL_OUTPUT, mode), exist_ok=True)


def load_splits():
    with open("../../configs/sequence_split.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

    return splits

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

            if frame_id not in annotations:
                annotations[frame_id] = []


            annotations[frame_id].append((class_id, x_min, y_min, width, height))

    return annotations

def convert_bbox_to_yolo(class_id, x_min, y_min, width, height, img_width, img_height):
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

def process_sequence(sequence_name, mode):

    sequence_path = os.path.join(RAW_DATASET, sequence_name)

    img_dir = os.path.join(sequence_path, "img1")
    gt_path = os.path.join(sequence_path, "gt/gt.txt")
    gameinfo_path = os.path.join(sequence_path, "gameinfo.ini")
    seqinfo_path = os.path.join(sequence_path, "seqinfo.ini")

    img_width, img_height = get_image_size(seqinfo_path)

    track_classes = load_tracklet_classes(gameinfo_path)
    annotations = load_annotations(gt_path, track_classes)

    image_output_dir = os.path.join(IMAGE_OUTPUT, mode)
    label_output_dir = os.path.join(LABEL_OUTPUT, mode)

    image_files = sorted(os.listdir(img_dir))

    for image_file in image_files:
        frame_id = int(os.path.splitext(image_file)[0])
        if (frame_id - 1) % 5 != 0:
            continue

        image_path = os.path.join(img_dir, image_file)

        annotation = annotations.get(frame_id, [])

        yolo_labels = []
        for label in annotation:
            class_id, x_min, y_min, width, height = label

            yolo_label = convert_bbox_to_yolo(class_id, x_min, y_min, width, height, img_width, img_height)

            if yolo_label is None:
                continue

            class_id, x_center, y_center, width, height = yolo_label

            yolo_label = (f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

            yolo_labels.append(yolo_label)

        new_image_filename = f"{sequence_name}_{frame_id:06d}.jpg"
        image_output_path = os.path.join(image_output_dir, new_image_filename)
        shutil.copyfile(image_path, image_output_path)

        new_label_filename = f"{sequence_name}_{frame_id:06d}.txt"
        label_output_path = os.path.join(label_output_dir, new_label_filename)

        with open(label_output_path, "w", encoding="utf-8") as f:
            for yolo_label in yolo_labels:
                f.write(yolo_label + "\n")




if __name__ == '__main__':
    splits = load_splits()

    for mode in ["train", "val"]:
        create_output_dirs(mode)

        for sequence_name in splits[mode]:
            print("Processing sequence: {} {}".format(sequence_name, mode))
            process_sequence(sequence_name, mode)


    print("Dataset conversion completed!")


