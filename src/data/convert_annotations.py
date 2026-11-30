import json
import configparser
import os
import cv2
from pprint import pprint

def load_splits():
    with open("../../configs/sequence_split.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

    return splits

CLASS_MAP = {
    "player team left": 0,
    "player team right": 0,
    "goalkeepers team left": 0,
    "goalkeeper team right": 0,
    "ball": 1
}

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

def get_image_size(seqinfo_path):
    config = configparser.ConfigParser()
    config.read(seqinfo_path)

    img_width = int(config["Sequence"]["imWidth"])
    img_height = int(config["Sequence"]["imHeight"])

    return img_width, img_height

def load_annotations(gt_path, track_classes):
    annotations = {}

    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:

            data = line.strip().split(",")[:6]
            frame_id = int(data[0])
            track_id = int(data[1])

            x_min, y_min, width, height = map(float, data[2:6])

            if track_id in track_classes:

                if frame_id not in annotations:
                    annotations[frame_id] = []

                class_id = track_classes[track_id]

                annotations[frame_id].append((class_id, x_min, y_min, width, height))


    return annotations

def convert_bbox_to_yolo(class_id, x_min, y_min, width, height, img_width, img_height):
    x_center = (x_min + width / 2) / img_width
    y_center = (y_min + height / 2) / img_height

    width /= img_width
    height /= img_height

    return class_id, x_center, y_center, width, height


if __name__ == '__main__':
    categories = ["player", "ball"]

    seqinfo_path = "../../datasets/raw/train/SNMOT-060/seqinfo.ini"
    img_dir = "../../datasets/raw/train/SNMOT-060/img1"
    track_classes = load_tracklet_classes("../../datasets/raw/train/SNMOT-060/gameinfo.ini")
    annotations = load_annotations("../../datasets/raw/train/SNMOT-060/gt/gt.txt", track_classes)

    image_files = sorted(os.listdir(img_dir))
    image_path = os.path.join(img_dir,image_files[700])
    image = cv2.imread(image_path)

    labels = annotations[701]

    img_width, img_height = get_image_size(seqinfo_path)
    yolo_labels = []


    for label in labels:
        class_id, x_min, y_min, width, height = label

        yolo_label = convert_bbox_to_yolo(class_id, x_min, y_min, width, height, img_width, img_height)

        class_id, x_center, y_center, width, height = yolo_label

        yolo_label = (f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        yolo_labels.append(yolo_label)

    pprint(yolo_labels)

