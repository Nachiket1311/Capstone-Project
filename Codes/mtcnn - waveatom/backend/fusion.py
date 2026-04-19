import numpy as np
import cv2
from waveatom.waveatom_features import extract_waveatom_features

def fuse_features(face, embedding):

    # Preprocessing for waveatom
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    face = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    waveatom_feat = extract_waveatom_features(face)

    norm = np.linalg.norm(waveatom_feat)
    if norm > 0:
        waveatom_feat = waveatom_feat / norm

    return waveatom_feat