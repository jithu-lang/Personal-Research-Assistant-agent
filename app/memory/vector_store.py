# app/memory/vector_store.py
import faiss
import numpy as np

class VectorStore:
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)
        self.documents = []  # list of dicts with content metadata

    def add(self, embeddings, documents):
        """
        embeddings: list of lists (float)
        documents: list of dicts (content,title,url)
        """
        if not embeddings:
            return
        vecs = np.array(embeddings).astype("float32")
        self.index.add(vecs)
        self.documents.extend(documents)

    def search(self, query_embedding, k=3):
        import numpy as np
        q = np.array([query_embedding]).astype("float32")
        D, I = self.index.search(q, k)
        results = []
        for idx in I[0]:
            if idx < len(self.documents):
                results.append(self.documents[idx])
        return results
