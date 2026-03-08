import numpy as np
import pickle
import faiss

from fastapi import FastAPI
from pydantic import BaseModel

from src.embeddings.embedder import Embedder
from src.cache.semantic_cache import SemanticCache
from src.clustering.fuzzy_cluster import FuzzyCluster
from src.vectorstore.faiss_store import FAISSStore


app = FastAPI()


class QueryRequest(BaseModel):
    query: str


print("Loading models...")

# Load embedding model
embedder = Embedder()


# -------------------------
# Load FAISS Vector Store
# -------------------------

index = faiss.read_index("models/faiss.index")

with open("models/documents.pkl", "rb") as f:
    documents = pickle.load(f)

vectorstore = FAISSStore(384)
vectorstore.index = index
vectorstore.documents = documents


# -------------------------
# Load Clustering
# -------------------------

cluster_centers = np.load("models/cluster_centers.npy")
cluster_membership = np.load("models/cluster_membership.npy")

cluster_model = FuzzyCluster(15)
cluster_model.centers = cluster_centers
cluster_model.membership = cluster_membership


# -------------------------
# Semantic Cache
# -------------------------

cache = SemanticCache()


# -------------------------
# Query Endpoint
# -------------------------

@app.post("/query")
def query_api(request: QueryRequest):

    query = request.query

    # Embed query
    query_embedding = embedder.embed_query(query)

    # (simple cluster assignment placeholder)
    cluster = cluster_model.get_dominant_cluster(0)

    # Check semantic cache
    entry, sim = cache.lookup(query_embedding)

    if entry:
        return {
            "query": query,
            "cache_hit": True,
            "matched_query": entry["query"],
            "similarity_score": float(sim) if sim is not None else None,
            "result": entry["result"],
            "dominant_cluster": int(entry["cluster"])
        }

    # Cache miss → search FAISS
    results = vectorstore.search(np.array([query_embedding]), k=3)

    result_text = " ".join(results)

    # Add to cache
    cache.add(query, query_embedding, result_text, cluster)

    return {
        "query": query,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": None,
        "result": result_text,
        "dominant_cluster": int(cluster)
    }


# -------------------------
# Cache Statistics
# -------------------------

@app.get("/cache/stats")
def cache_stats():

    stats = cache.stats()

    return {
        "total_entries": int(stats["total_entries"]),
        "hit_count": int(stats["hit_count"]),
        "miss_count": int(stats["miss_count"]),
        "hit_rate": float(stats["hit_rate"])
    }


# -------------------------
# Clear Cache
# -------------------------

@app.delete("/cache")
def clear_cache():

    cache.clear()

    return {"message": "Cache cleared"}