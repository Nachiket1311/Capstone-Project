import os
import cv2

from backend.detector import detect_faces
from backend.recognizer import get_embedding
from backend.fusion import fuse_features
from backend.database import load_db, save_db
from backend.recognition import build_faiss_index

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_first_image(person_dir):
    for filename in sorted(os.listdir(person_dir)):
        full_path = os.path.join(person_dir, filename)
        if not os.path.isfile(full_path):
            continue
        ext = os.path.splitext(filename)[1].lower()
        if ext in VALID_EXTENSIONS:
            return full_path
    return None


def get_first_valid_face_crop(frame, faces):
    frame_h, frame_w = frame.shape[:2]

    for x, y, w, h in faces:
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(frame_w, int(x + w))
        y2 = min(frame_h, int(y + h))

        if x2 <= x1 or y2 <= y1:
            continue

        face = frame[y1:y2, x1:x2]
        if face is not None and face.size > 0:
            return face

    return None


def register_from_dataset(dataset_root):
    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(f"Dataset folder not found: {dataset_root}")

    users = load_db()
    stats = {
        "registered": 0,
        "skipped_no_image": 0,
        "skipped_no_face": 0,
        "errors": 0,
    }

    for person_name in sorted(os.listdir(dataset_root)):
        person_dir = os.path.join(dataset_root, person_name)
        if not os.path.isdir(person_dir):
            continue

        image_path = find_first_image(person_dir)
        if image_path is None:
            stats["skipped_no_image"] += 1
            continue

        frame = cv2.imread(image_path)
        if frame is None:
            stats["errors"] += 1
            print(f"[ERROR] Could not read image: {image_path}")
            continue

        faces = detect_faces(frame)
        if len(faces) == 0:
            stats["skipped_no_face"] += 1
            print(f"[SKIP] No face detected for {person_name}: {image_path}")
            continue

        face = get_first_valid_face_crop(frame, faces)
        if face is None:
            stats["errors"] += 1
            print(f"[ERROR] Empty face crop for {person_name}: {image_path}")
            continue

        emb = get_embedding(face)
        fused = fuse_features(face, emb)
        users[person_name] = fused.tolist()
        stats["registered"] += 1

    save_db(users)
    build_faiss_index()

    return stats


def main():
    project_root = os.path.dirname(__file__)
    dataset_root = os.path.abspath(os.path.join(project_root, "..", "dataset1"))

    print(f"[INFO] Using dataset: {dataset_root}")
    stats = register_from_dataset(dataset_root)

    print("\n[SUMMARY] mtcnn - waveatom")
    print(f"registered      : {stats['registered']}")
    print(f"skipped_no_image: {stats['skipped_no_image']}")
    print(f"skipped_no_face : {stats['skipped_no_face']}")
    print(f"errors          : {stats['errors']}")


if __name__ == "__main__":
    main()
