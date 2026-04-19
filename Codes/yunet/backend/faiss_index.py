import faiss
import numpy as np


class FaissIndex:

    def __init__(self):

        self.index = None
        self.labels = []


    def build_index(self, embeddings, labels):

        embeddings = np.array(embeddings).astype("float32")

        if embeddings.size == 0:
            self.index = None
            self.labels = []
            return

        dim = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dim)

        faiss.normalize_L2(embeddings)

        self.index.add(embeddings)

        self.labels = labels


    def search(self, query, k=1):

        if self.index is None:
            return np.array([[0.0]]), np.array([[-1]])

        query = np.array(query).astype("float32").reshape(1,-1)

        faiss.normalize_L2(query)

        D, I = self.index.search(query, k)

        return D, I


    def get_label(self, idx):

        return self.labels[idx]