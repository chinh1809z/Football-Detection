from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("runs/detect/train-6/weights/last.pt")
    model.train(resume=True)

# from ultralytics import YOLO
#
# if __name__ == '__main__':
#     model = YOLO("yolo11s.pt")
#
#     # Training
#     model.train(
#         data = "configs/data.yaml",
#         epochs = 50,
#         imgsz = 640,
#         batch = 8,
#         device = 0
#     )
