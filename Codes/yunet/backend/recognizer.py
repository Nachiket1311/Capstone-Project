import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1

resnet = InceptionResnetV1(pretrained='vggface2').eval()

def get_embedding(face):
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    face = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    face = cv2.resize(face, (160, 160))

    face_tensor = torch.from_numpy(face).permute(2, 0, 1).float() / 255.0
    face_tensor = (face_tensor - 0.5) / 0.5
    face_tensor = face_tensor.unsqueeze(0)

    with torch.no_grad():
        embedding = resnet(face_tensor).squeeze().cpu().numpy().astype(np.float32)

    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm

    return embedding