from pyexpat import features

import numpy as np
import cv2       

def extract_waveatom_features(face_img,
                              scales=4,
                              orientations=8,
                              resize=(128,128),
                              gaussian_sigma=1.5):
    """
    WaveAtom-like feature extraction using Gaussian filters
    in frequency domain.

    Output: 128-dimensional feature vector
    """

    # -----------------------------
    # Convert to grayscale
    # -----------------------------
    if len(face_img.shape) == 3:
        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    face_img = cv2.resize(face_img, resize)

    # -----------------------------
    # Gaussian smoothing
    # -----------------------------
    face_img = cv2.GaussianBlur(face_img, (5,5), gaussian_sigma)

    face_img = face_img.astype(np.float32) / 255.0

    H, W = face_img.shape

    # -----------------------------
    # FFT
    # -----------------------------
    F = np.abs(np.fft.fftshift(np.fft.fft2(face_img)))

    cy = H // 2
    cx = W // 2

    # coordinate grid
    y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')

    dy = y - cy
    dx = x - cx

    r = np.sqrt(dx**2 + dy**2)
    angle = np.arctan2(dy, dx)

    features = []

    # -----------------------------
    # Frequency filters
    # -----------------------------
    for s in range(1, scales+1):

        max_r = min(H, W) / 2
        radius = max_r / (2 ** (s-1))

        radial = np.exp(-(r-radius)**2 / (2*(radius/2)**2))

        for o in range(orientations):

            theta = np.pi * o / orientations

            angle_diff = np.angle(np.exp(1j*(angle - theta)))
            angular = np.exp(-(angle_diff**2) / (2*(np.pi/orientations)**2))

            mask = radial * angular

            filtered = F * mask

            spatial = np.fft.ifft2(np.fft.ifftshift(filtered))

            mag = np.log1p(np.abs(spatial))

            # -----------------------------
            # 4 statistical features
            # -----------------------------
            mean = np.mean(mag)
            std = np.std(mag)
            energy = np.sum(mag**2)
            max_val = np.max(mag)

            features.extend([mean, std, energy, max_val])

    # -----------------------------
    # Convert to vector
    # -----------------------------
    feature_vector = np.array(features, dtype=np.float32)

    # -----------------------------
    # Standardization
    # -----------------------------
    feature_vector = (feature_vector - np.mean(feature_vector)) / (np.std(feature_vector) + 1e-8)

    # -----------------------------
    # L2 Normalization
    # -----------------------------
    norm = np.linalg.norm(feature_vector)
    if norm > 0:
        feature_vector = feature_vector / norm

    return feature_vector