import numpy as np
import cv2
from waveatom.waveatom_features import extract_waveatom_features

def fuse_features(face, embedding):

    # Preprocessing for waveatom
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    face = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    waveatom_feat = extract_waveatom_features(face)

    fused = np.concatenate((embedding.flatten(), waveatom_feat))

    fused = fused / np.linalg.norm(fused)

    return fused