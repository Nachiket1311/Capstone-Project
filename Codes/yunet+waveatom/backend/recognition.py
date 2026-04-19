import numpy as np
from backend.database import load_db
from backend.faiss_index import FaissIndex
from datetime import datetime

# Global FAISS index
faiss_idx = None

def build_faiss_index():
    global faiss_idx
    users = load_db()
    if not users:
        faiss_idx = None
        return

    embeddings = []
    labels = []
    for name, feature in users.items():
        feature = np.array(feature, dtype=np.float32)
        embeddings.append(feature)
        labels.append(name)

    if not embeddings:
        faiss_idx = None
        return

    embeddings = np.array(embeddings)
    faiss_idx = FaissIndex()
    faiss_idx.build_index(embeddings, labels)

def recognize_user(query_feature, threshold=0.75):

    if faiss_idx is None:
        build_faiss_index()
        if faiss_idx is None:
            return "Unknown", 0.0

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

    query_feature = np.array(query_feature, dtype=np.float32).reshape(1, -1)

    D, I = faiss_idx.search(query_feature, k=2)

    best_score = D[0][0]
    best_idx = I[0][0]
    second_best_score = D[0][1] if len(D[0]) > 1 else 0.0

    best_name = faiss_idx.get_label(best_idx) if best_idx >= 0 else "Unknown"

    # require strong and unique match
    if best_score > threshold and (best_score - second_best_score) >= 0.05:
        return best_name, best_score, second_best_score
    else:
        return "Unknown", best_score, second_best_score