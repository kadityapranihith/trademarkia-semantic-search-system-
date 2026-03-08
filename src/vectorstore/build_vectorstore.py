import numpy as np
import pickle

from src.vectorstore.faiss_store import FAISSStore


print("Loading embeddings...")

embeddings = np.load("models/doc_embeddings.npy")

with open("models/documents.pkl", "rb") as f:
    documents = pickle.load(f)

dimension = embeddings.shape[1]

print("Embedding dimension:", dimension)

store = FAISSStore(dimension)

print("Adding documents to FAISS...")

store.add_documents(embeddings, documents)

store.save()

print("FAISS index created successfully.")