import numpy as np
import pickle

from src.ingestion.load_dataset import load_dataset
from src.embeddings.embedder import Embedder


print("Loading dataset...")

documents, labels = load_dataset()

print("Total documents:", len(documents))


print("Loading embedding model...")

embedder = Embedder()


print("Generating embeddings...")

embeddings = embedder.embed_documents(documents)


print("Embedding shape:", embeddings.shape)


print("Saving embeddings...")

np.save("models/doc_embeddings.npy", embeddings)

np.save("models/doc_labels.npy", labels)

with open("models/documents.pkl", "wb") as f:
    pickle.dump(documents, f)


print("Embeddings saved successfully.")