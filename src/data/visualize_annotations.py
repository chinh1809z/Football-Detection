import os
import cv2

IMAGE_DIR = "../../datasets/processed/images/train"
LABEL_DIR = "../../datasets/processed/labels/train"

def load_image_and_labels(image_name):
    image_path = os.path.join(IMAGE_DIR, image_name)

    label_name = os.path.splitext(image_name)[0] + ".txt"
    label_path = os.path.join(LABEL_DIR, label_name)

    image = cv2.imread(image_path)

    if image is None:
        return None, []

    labels = []

    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            data = line.strip().split()

            class_id = int(data[0])
            x_center, y_center, width, height = map(float, data[1:])

            labels.append((class_id, x_center, y_center, width, height))

    return image, labels

def draw_annotations(image, labels):
    img_height, img_width = image.shape[:2]

    for label in labels:
        class_id, x_center, y_center, width, height = label

        # Chuyen toa do YOLO ve Pixel
        x_center = x_center * img_width
        y_center = y_center * img_height

        width = width * img_width
        height = height * img_height

        # Tinh toa do hai goc bounding box
        x_min = int(x_center - width / 2)
        y_min = int(y_center - height / 2)
        x_max = int(x_center + width / 2)
        y_max = int(y_center + height / 2)

        # Chon ten class
        class_name = "player" if class_id == 0 else "ball"

        # Ve bounding box
        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

        # Hien thi class name
        cv2.putText(image, class_name, (x_min, y_min), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    return image

if __name__ == '__main__':
    image_files = sorted(os.listdir(IMAGE_DIR))

    image_name = image_files[3000]

    image, labels = load_image_and_labels(image_name)

    image = draw_annotations(image, labels)

    display_image = cv2.resize(image, (960, 540))
    cv2.imshow("image", display_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
