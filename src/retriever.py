from src.embeddings import EmbeddingModel
from src.vectorstore import VectorStoreFAISS
import numpy as np

class Retriever:
    def __init__(self):
        self.embedder = EmbeddingModel()
        self.store = VectorStoreFAISS(dim=384)  # 384 = dim de MiniLM
    
    def index_documents(self, documents):
        vectors = self.embedder.encode(documents)
        self.store.add(vectors, documents)
        self.store.save()
    
    def retrieve(self, query, k=3):
        q_vec = self.embedder.encode(query).astype("float32")
        return self.store.search(q_vec, k)
