import numpy as np
from backend.database import load_db
from backend.faiss_index import FaissIndex
from datetime import datetime
from collections import Counter

# Global FAISS index
faiss_idx = None

def _to_1d_float32(feature):
    arr = np.array(feature, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr

def build_faiss_index(target_dim=None):
    global faiss_idx
    users = load_db()
    if not users:
        faiss_idx = None
        return

    processed = []
    for name, feature in users.items():
        try:
            vec = _to_1d_float32(feature)
        except Exception:
            continue
        if vec.size == 0:
            continue
        processed.append((name, vec))

    if not processed:
        faiss_idx = None
        return

    if target_dim is None:
        dim_counts = Counter(vec.shape[0] for _, vec in processed)
        target_dim = dim_counts.most_common(1)[0][0]

    embeddings = []
    labels = []
    for name, vec in processed:
        if vec.shape[0] != target_dim:
            continue
        embeddings.append(vec)
        labels.append(name)

    if not embeddings:
        faiss_idx = None
        return

    embeddings = np.array(embeddings)
    faiss_idx = FaissIndex()
    faiss_idx.build_index(embeddings, labels)

def recognize_user(query_feature, threshold=0.75):

    query_feature = np.array(query_feature, dtype=np.float32).reshape(1, -1)
    query_dim = query_feature.shape[1]

    if faiss_idx is None:
        build_faiss_index(target_dim=query_dim)
        if faiss_idx is None:
            return "Unknown", 0.0, 0.0

    if faiss_idx.index is None or faiss_idx.index.d != query_dim:
        build_faiss_index(target_dim=query_dim)
        if faiss_idx is None:
            return "Unknown", 0.0, 0.0

    current_hour = datetime.now().hour

    # Strict baseline. Do not force lower than 0.75.
    time_threshold = 0.75
    if 6 <= current_hour < 7:       
        time_threshold = 0.75
    elif 8 <= current_hour < 12:    
        time_threshold = 0.75
    elif 13 <= current_hour < 17:    
        time_threshold = 0.75
    elif 18 <= current_hour < 20:    
        time_threshold = 0.75
    else:                            
        time_threshold = 0.75

    threshold = max(threshold, time_threshold)

    k = 2 if len(faiss_idx.labels) > 1 else 1

    try:
        D, I = faiss_idx.search(query_feature, k=k)
    except AssertionError:
        build_faiss_index(target_dim=query_dim)
        if faiss_idx is None:
            return "Unknown", 0.0, 0.0
        k = 2 if len(faiss_idx.labels) > 1 else 1
        D, I = faiss_idx.search(query_feature, k=k)

    best_score = D[0][0]
    best_idx = I[0][0]
    second_best_score = D[0][1] if len(D[0]) > 1 else 0.0

    best_name = faiss_idx.get_label(best_idx) if best_idx >= 0 else "Unknown"

    # require strong and unique match
    if best_score > threshold and (best_score - second_best_score) >= 0.05:
        return best_name, best_score, second_best_score
    else:
        return "Unknown", best_score, second_best_score