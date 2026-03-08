import faiss
import numpy as np
import pickle


class FAISSStore:

    def __init__(self, dimension):

        self.index = faiss.IndexFlatL2(dimension)
        self.documents = []

    def add_documents(self, embeddings, documents):

        self.index.add(np.array(embeddings))
        self.documents.extend(documents)

    def search(self, query_embedding, k=5):

        distances, indices = self.index.search(query_embedding, k)

        results = [self.documents[i] for i in indices[0]]

        return results

    def save(self):

        faiss.write_index(self.index, "models/faiss.index")

        with open("models/documents.pkl", "wb") as f:
            pickle.dump(self.documents, f)

    def load(self):

        self.index = faiss.read_index("models/faiss.index")

        with open("models/documents.pkl", "rb") as f:
            self.documents = pickle.load(f)