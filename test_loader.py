from src.ingestion.load_dataset import (load_dataset)

docs, labels = load_dataset()

print("Total documents:", len(docs))
print("Total categories:", len(set(labels)))

print("\nExample category:")
print(labels[0])

print("\nExample document snippet:")
print(docs[0][:300])