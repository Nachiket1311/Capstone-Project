import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_ORDER = ["mtcnn-waveatom", "yunet", "yunet+waveatom"]


@dataclass
class ProbeRecord:
    image_path: str
    true_user: str
    pred_user: str
    genuine_score: float
    impostor_score: float
    rank: int
    split: str


@dataclass
class ModelConfig:
    key: str
    folder_name: str
    uses_facenet: bool
    uses_waveatom: bool


MODEL_CONFIGS = {
    "mtcnn-waveatom": ModelConfig(
        key="mtcnn-waveatom",
        folder_name="mtcnn - waveatom",
        uses_facenet=False,
        uses_waveatom=True,
    ),
    "yunet": ModelConfig(
        key="yunet",
        folder_name="yunet",
        uses_facenet=True,
        uses_waveatom=False,
    ),
    "yunet+waveatom": ModelConfig(
        key="yunet+waveatom",
        folder_name="yunet+waveatom",
        uses_facenet=True,
        uses_waveatom=True,
    ),
}


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 0:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


def load_waveatom_extractor(project_root: Path):
    import importlib.util

    waveatom_file = project_root / "mtcnn - waveatom" / "waveatom" / "waveatom_features.py"
    spec = importlib.util.spec_from_file_location("waveatom_features_root_eval", str(waveatom_file))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load WaveAtom extractor from {waveatom_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.extract_waveatom_features


def get_face_detector(model_folder: Path):
    model_path = model_folder / "models" / "face_detection_yunet_2023mar.onnx"
    detector = cv2.FaceDetectorYN.create(str(model_path), "", (800, 800), score_threshold=0.6)
    return detector


def detect_first_face_crop(detector, frame: np.ndarray) -> Optional[np.ndarray]:
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)
    if faces is None or len(faces) == 0:
        return None

    for face in faces:
        x, y, fw, fh = face[:4].astype(int)
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(w, int(x + fw))
        y2 = min(h, int(y + fh))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = frame[y1:y2, x1:x2]
        if crop is not None and crop.size > 0:
            return crop
    return None


def facenet_embedding(face_bgr: np.ndarray, resnet) -> np.ndarray:
    import torch

    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    face = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    face = cv2.resize(face, (160, 160))

    face_tensor = torch.from_numpy(face).permute(2, 0, 1).float() / 255.0
    face_tensor = (face_tensor - 0.5) / 0.5
    face_tensor = face_tensor.unsqueeze(0)

    with torch.no_grad():
        emb = resnet(face_tensor).squeeze().cpu().numpy().astype(np.float32)

    return l2_normalize(emb)


def waveatom_embedding(face_bgr: np.ndarray, extract_waveatom_features) -> np.ndarray:
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    face = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    emb = extract_waveatom_features(face)
    return l2_normalize(np.array(emb, dtype=np.float32).flatten())


def fused_embedding(face_bgr: np.ndarray, resnet, extract_waveatom_features) -> np.ndarray:
    base = facenet_embedding(face_bgr, resnet)

    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    face = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    wave = extract_waveatom_features(face)
    wave = np.array(wave, dtype=np.float32).flatten()

    fused = np.concatenate((base.flatten(), wave)).astype(np.float32)
    return l2_normalize(fused)


def collect_dataset_images(dataset_root: Path, max_images_per_person: int = 0) -> List[Tuple[str, str]]:
    samples: List[Tuple[str, str]] = []
    for person in sorted(os.listdir(dataset_root)):
        person_dir = dataset_root / person
        if not person_dir.is_dir():
            continue

        person_images = []
        for filename in sorted(os.listdir(person_dir)):
            fpath = person_dir / filename
            if not fpath.is_file():
                continue
            if fpath.suffix.lower() in VALID_EXTENSIONS:
                person_images.append(str(fpath))

        if max_images_per_person > 0:
            person_images = person_images[:max_images_per_person]

        for img_path in person_images:
            samples.append((img_path, person))

    return samples


def split_name_for_path(path: str) -> str:
    digest = hashlib.md5(path.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def build_gallery(model_folder: Path) -> Tuple[List[str], np.ndarray, Dict[str, int]]:
    users_path = model_folder / "database" / "users.json"
    with open(users_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    labels: List[str] = []
    vectors: List[np.ndarray] = []

    for user, vec in data.items():
        arr = np.array(vec, dtype=np.float32).flatten()
        if arr.size == 0:
            continue
        labels.append(user)
        vectors.append(l2_normalize(arr))

    if not vectors:
        raise RuntimeError(f"No gallery vectors found in {users_path}")

    matrix = np.vstack(vectors).astype(np.float32)
    label_to_index = {u: i for i, u in enumerate(labels)}
    return labels, matrix, label_to_index


def compute_roc_eer(labels: np.ndarray, scores: np.ndarray):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    auroc = float(auc(fpr, tpr))

    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    eer_threshold = float(thresholds[idx])
    return fpr, tpr, auroc, eer, eer_threshold


def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    preds = (scores >= threshold).astype(np.int32)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
    }


def split_records(records: List[ProbeRecord]) -> Dict[str, List[ProbeRecord]]:
    out = {"train": [], "val": [], "test": []}
    for rec in records:
        out[rec.split].append(rec)
    return out


def make_pair_arrays(records: List[ProbeRecord]) -> Tuple[np.ndarray, np.ndarray]:
    labels: List[int] = []
    scores: List[float] = []

    for rec in records:
        labels.append(1)
        scores.append(float(rec.genuine_score))

        labels.append(0)
        scores.append(float(rec.impostor_score))

    return np.array(labels, dtype=np.int32), np.array(scores, dtype=np.float32)


def cmc_metrics(records: List[ProbeRecord]) -> Dict[str, float]:
    if not records:
        return {"r1": 0.0, "r5": 0.0}

    ranks = np.array([r.rank for r in records], dtype=np.int32)
    r1 = float(np.mean(ranks <= 1))
    r5 = float(np.mean(ranks <= 5))
    return {"r1": r1, "r5": r5}


def plot_curves(model_key: str, fpr: np.ndarray, tpr: np.ndarray, auroc: float,
                pr_recall: np.ndarray, pr_precision: np.ndarray, aupr: float,
                out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{model_key}_roc_pr.png"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(fpr, tpr, lw=2, label=f"ROC AUC = {auroc:.4f}")
    axes[0].plot([0, 1], [0, 1], "--", lw=1)
    axes[0].set_title(f"ROC Curve - {model_key}")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="lower right")

    axes[1].plot(pr_recall, pr_precision, lw=2, label=f"PR AUC = {aupr:.4f}")
    axes[1].set_title(f"Precision-Recall Curve - {model_key}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


def evaluate_model(
    project_root: Path,
    dataset_samples: List[Tuple[str, str]],
    cfg: ModelConfig,
    extract_waveatom_features,
    shared_facenet,
):
    model_folder = project_root / cfg.folder_name
    gallery_labels, gallery_matrix, label_to_index = build_gallery(model_folder)
    detector = get_face_detector(model_folder)

    gallery_dim = int(gallery_matrix.shape[1])

    records: List[ProbeRecord] = []
    stats = {
        "total_images": len(dataset_samples),
        "processed": 0,
        "read_fail": 0,
        "no_face": 0,
        "dim_mismatch": 0,
        "not_in_gallery": 0,
    }

    for idx, (img_path, true_user) in enumerate(dataset_samples, start=1):
        frame = cv2.imread(img_path)
        if frame is None:
            stats["read_fail"] += 1
            continue

        face = detect_first_face_crop(detector, frame)
        if face is None:
            stats["no_face"] += 1
            continue

        if cfg.uses_facenet and cfg.uses_waveatom:
            emb = fused_embedding(face, shared_facenet, extract_waveatom_features)
        elif cfg.uses_facenet:
            emb = facenet_embedding(face, shared_facenet)
        else:
            emb = waveatom_embedding(face, extract_waveatom_features)

        if emb.shape[0] != gallery_dim:
            stats["dim_mismatch"] += 1
            continue

        true_idx = label_to_index.get(true_user)
        if true_idx is None:
            stats["not_in_gallery"] += 1
            continue

        emb = l2_normalize(emb)
        sims = gallery_matrix @ emb

        pred_idx = int(np.argmax(sims))
        pred_user = gallery_labels[pred_idx]

        genuine_score = float(sims[true_idx])

        if sims.shape[0] > 1:
            temp = sims.copy()
            temp[true_idx] = -np.inf
            impostor_score = float(np.max(temp))
        else:
            impostor_score = -1.0

        order = np.argsort(-sims) # type: ignore
        rank = int(np.where(order == true_idx)[0][0] + 1)

        split = split_name_for_path(img_path)
        records.append(
            ProbeRecord(
                image_path=img_path,
                true_user=true_user,
                pred_user=pred_user,
                genuine_score=genuine_score,
                impostor_score=impostor_score,
                rank=rank,
                split=split,
            )
        )
        stats["processed"] += 1

        if idx % 200 == 0:
            print(f"[{cfg.key}] Processed {idx}/{len(dataset_samples)} images...")

    if not records:
        raise RuntimeError(f"No valid probe records produced for model: {cfg.key}")

    split_map = split_records(records)

    labels_train, scores_train = make_pair_arrays(split_map["train"])
    labels_val, scores_val = make_pair_arrays(split_map["val"])
    labels_test, scores_test = make_pair_arrays(split_map["test"])

    if labels_val.size == 0:
        labels_val, scores_val = make_pair_arrays(records)

    fpr_val, tpr_val, auroc_val, eer, eer_threshold = compute_roc_eer(labels_val, scores_val)

    train_metrics = binary_metrics(labels_train, scores_train, eer_threshold) if labels_train.size else {
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
    }
    val_metrics = binary_metrics(labels_val, scores_val, eer_threshold)

    labels_curve = labels_test if labels_test.size else labels_val
    scores_curve = scores_test if scores_test.size else scores_val

    test_metrics = binary_metrics(labels_curve, scores_curve, eer_threshold)
    fpr_test, tpr_test, auroc_test, _, _ = compute_roc_eer(labels_curve, scores_curve)

    pr_precision, pr_recall, _ = precision_recall_curve(labels_curve, scores_curve)
    aupr = float(auc(pr_recall, pr_precision))

    cmc_split = split_map["test"] if split_map["test"] else records
    cmc = cmc_metrics(cmc_split)

    plot_dir = project_root / "metrics_plots_dataset1"
    plot_curves(cfg.key, fpr_test, tpr_test, auroc_test, pr_recall, pr_precision, aupr, plot_dir)

    return {
        "model": cfg.key,
        "model_folder": cfg.folder_name,
        "gallery_users": int(len(gallery_labels)),
        "gallery_dimension": gallery_dim,
        "stats": stats,
        "split_counts": {
            "train": int(len(split_map["train"])),
            "val": int(len(split_map["val"])),
            "test": int(len(split_map["test"])),
        },
        "threshold_from_eer": eer_threshold,
        "eer": eer,
        "training_accuracy": train_metrics["accuracy"],
        "validation_accuracy": val_metrics["accuracy"],
        "testing_accuracy": test_metrics["accuracy"],
        "training_precision": train_metrics["precision"],
        "training_recall": train_metrics["recall"],
        "training_f1": train_metrics["f1"],
        "validation_precision": val_metrics["precision"],
        "validation_recall": val_metrics["recall"],
        "validation_f1": val_metrics["f1"],
        "testing_precision": test_metrics["precision"],
        "testing_recall": test_metrics["recall"],
        "testing_f1": test_metrics["f1"],
        "au_roc": auroc_test,
        "au_pr": aupr,
        "cmc_r1": cmc["r1"],
        "cmc_r5": cmc["r5"],
        "roc_points": {
            "fpr": fpr_val.tolist(),
            "tpr": tpr_val.tolist(),
        },
    }


def print_model_report(result: Dict):
    print("=" * 80)
    print(f"MODEL: {result['model']}")
    print("=" * 80)
    print(f"Gallery users: {result['gallery_users']} | Embedding dim: {result['gallery_dimension']}")
    print(f"Processed images: {result['stats']['processed']} / {result['stats']['total_images']}")
    print(
        "Skipped -> read_fail: {read_fail}, no_face: {no_face}, dim_mismatch: {dim_mismatch}, "
        "not_in_gallery: {not_in_gallery}".format(**result["stats"])
    )
    print(
        f"Splits -> train: {result['split_counts']['train']}, "
        f"val: {result['split_counts']['val']}, test: {result['split_counts']['test']}"
    )

    print("\nThreshold (from Validation EER):")
    print(f"  EER: {result['eer']:.4f}")
    print(f"  Threshold: {result['threshold_from_eer']:.4f}")

    print("\nTraining Metrics:")
    print(f"  Accuracy : {result['training_accuracy']:.4f}")
    print(f"  Precision: {result['training_precision']:.4f}")
    print(f"  Recall   : {result['training_recall']:.4f}")
    print(f"  F1 Score : {result['training_f1']:.4f}")

    print("\nValidation Metrics:")
    print(f"  Accuracy : {result['validation_accuracy']:.4f}")
    print(f"  Precision: {result['validation_precision']:.4f}")
    print(f"  Recall   : {result['validation_recall']:.4f}")
    print(f"  F1 Score : {result['validation_f1']:.4f}")

    print("\nTesting Metrics:")
    print(f"  Accuracy : {result['testing_accuracy']:.4f}")
    print(f"  Precision: {result['testing_precision']:.4f}")
    print(f"  Recall   : {result['testing_recall']:.4f}")
    print(f"  F1 Score : {result['testing_f1']:.4f}")

    print("\nCurve Metrics:")
    print(f"  AU ROC: {result['au_roc']:.4f}")
    print(f"  AU PR : {result['au_pr']:.4f}")

    print("\nCMC Metrics:")
    print(f"  R1 Accuracy: {result['cmc_r1']:.4f}")
    print(f"  R5 Accuracy: {result['cmc_r5']:.4f}")



def save_summary(project_root: Path, all_results: List[Dict]):
    json_path = project_root / "dataset1_all_images_metrics.json"
    csv_path = project_root / "dataset1_all_images_metrics.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"results": all_results}, f, indent=2)

    headers = [
        "model",
        "training_accuracy",
        "validation_accuracy",
        "testing_accuracy",
        "training_precision",
        "training_recall",
        "training_f1",
        "validation_precision",
        "validation_recall",
        "validation_f1",
        "testing_precision",
        "testing_recall",
        "testing_f1",
        "au_roc",
        "eer",
        "threshold_from_eer",
        "au_pr",
        "cmc_r1",
        "cmc_r5",
        "processed_images",
        "total_images",
    ]

    lines = [",".join(headers)]
    for r in all_results:
        vals = [
            r["model"],
            f"{r['training_accuracy']:.6f}",
            f"{r['validation_accuracy']:.6f}",
            f"{r['testing_accuracy']:.6f}",
            f"{r['training_precision']:.6f}",
            f"{r['training_recall']:.6f}",
            f"{r['training_f1']:.6f}",
            f"{r['validation_precision']:.6f}",
            f"{r['validation_recall']:.6f}",
            f"{r['validation_f1']:.6f}",
            f"{r['testing_precision']:.6f}",
            f"{r['testing_recall']:.6f}",
            f"{r['testing_f1']:.6f}",
            f"{r['au_roc']:.6f}",
            f"{r['eer']:.6f}",
            f"{r['threshold_from_eer']:.6f}",
            f"{r['au_pr']:.6f}",
            f"{r['cmc_r1']:.6f}",
            f"{r['cmc_r5']:.6f}",
            str(r["stats"]["processed"]),
            str(r["stats"]["total_images"]),
        ]
        lines.append(",".join(vals))

    csv_path.write_text("\n".join(lines), encoding="utf-8")

    print("\nSaved outputs:")
    print(f"  - {json_path}")
    print(f"  - {csv_path}")
    print(f"  - {project_root / 'metrics_plots_dataset1'}")


def parse_models(value: str) -> List[str]:
    if value.strip().lower() == "all":
        return MODEL_ORDER.copy()
    out = []
    for token in value.split(","):
        key = token.strip()
        if key in MODEL_CONFIGS:
            out.append(key)
    if not out:
        raise ValueError("No valid model keys provided. Use all or comma-separated keys from: " + ", ".join(MODEL_ORDER))
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate dataset1 all images (all folders) with model-wise biometric metrics."
    )
    parser.add_argument("--dataset", default="dataset1", help="Path to dataset1 folder")
    parser.add_argument(
        "--models",
        default="all",
        help="Model keys: all or comma-separated from mtcnn-waveatom,yunet,yunet+waveatom",
    )
    parser.add_argument(
        "--max-images-per-person",
        type=int,
        default=0,
        help="Optional cap per person folder for faster dry-runs (0 = use all images)",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    dataset_root = (project_root / args.dataset).resolve()

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_root}")

    model_keys = parse_models(args.models)

    print("=" * 80)
    print("DATASET1 ALL-IMAGES MODEL EVALUATION")
    print("=" * 80)
    print(f"Dataset: {dataset_root}")
    print(f"Models : {', '.join(model_keys)}")

    samples = collect_dataset_images(dataset_root, max_images_per_person=args.max_images_per_person)
    if not samples:
        raise RuntimeError(f"No images found in dataset: {dataset_root}")

    print(f"Total probe images collected: {len(samples)}")

    # Shared heavy components.
    extract_waveatom_features = load_waveatom_extractor(project_root)

    facenet_model = None
    if any(MODEL_CONFIGS[k].uses_facenet for k in model_keys):
        from facenet_pytorch import InceptionResnetV1

        facenet_model = InceptionResnetV1(pretrained="vggface2").eval()

    all_results: List[Dict] = []

    for key in model_keys:
        cfg = MODEL_CONFIGS[key]
        print(f"\nRunning model: {key}")
        result = evaluate_model(
            project_root=project_root,
            dataset_samples=samples,
            cfg=cfg,
            extract_waveatom_features=extract_waveatom_features,
            shared_facenet=facenet_model,
        )
        print_model_report(result)
        all_results.append(result)

    save_summary(project_root, all_results)


if __name__ == "__main__":
    main()
