import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

# Initialize MTCNN for face detection and InceptionResnetV1 for recognition
mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20, thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True, device='cpu')
resnet = InceptionResnetV1(pretrained='vggface2').eval()

def get_embedding(face):
    # Preprocessing for better accuracy
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    face = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Resize to 160x160 for facenet
    face = cv2.resize(face, (160, 160))

    # Convert to tensor
    face_tensor = torch.from_numpy(face).permute(2, 0, 1).float() / 255.0
    face_tensor = (face_tensor - 0.5) / 0.5  # Normalize
    face_tensor = face_tensor.unsqueeze(0)

    # Get embedding
    with torch.no_grad():
        embedding = resnet(face_tensor).squeeze().numpy()

    return embedding