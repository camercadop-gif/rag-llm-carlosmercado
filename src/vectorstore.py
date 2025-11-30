import faiss
import numpy as np
import os
import pickle

class VectorStoreFAISS:
    def __init__(self, dim, index_path="faiss.index", metadata_path="metadata.pkl"):
        self.dim = dim
        self.index_path = index_path
        self.metadata_path = metadata_path
        
        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
            self.metadata = pickle.load(open(metadata_path, "rb"))
        else:
            self.index = faiss.IndexFlatL2(dim)
            self.metadata = []

    def add(self, vectors, metadatas):
        self.index.add(vectors)
        self.metadata.extend(metadatas)

    def search(self, query_vector, k=3):
        D, I = self.index.search(query_vector, k)
        results = []
        for idx in I[0]:
            results.append(self.metadata[idx])
        return results

    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)
