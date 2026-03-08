from src.ingestion.load_dataset import load_dataset
from src.embeddings.embedder import Embedder

print("Loading dataset...")

docs, labels = load_dataset()

print("Documents:", len(docs))

print("Loading embedding model...")

embedder = Embedder()

print("Generating embeddings...")

embeddings = embedder.embed_documents(docs)

print("Embedding shape:", embeddings.shape)