import cv2
import os

model_path = os.path.join(os.path.dirname(__file__), "..", "models", "face_detection_yunet_2023mar.onnx")

detector = cv2.FaceDetectorYN.create(
    model_path,
    "",
    (800, 800),
    score_threshold=0.6
)

def detect_faces(frame):

    h, w, _ = frame.shape
    detector.setInputSize((w, h))

    _, faces = detector.detect(frame)

    boxes = []

    if faces is not None:
        for face in faces:
            x, y, w, h = face[:4].astype(int)
            boxes.append((x,y,w,h))

    return boxes