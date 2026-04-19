import cv2
from waveatom.waveatom_features import extract_waveatom_features

def get_embedding(face):
    # Keep preprocessing consistent before WaveAtom extraction.
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    face = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    return extract_waveatom_features(face)