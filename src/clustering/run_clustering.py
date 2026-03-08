import numpy as np
from src.clustering.fuzzy_cluster import FuzzyCluster


print("Loading embeddings...")

embeddings = np.load("models/doc_embeddings.npy")


print("Embedding shape:", embeddings.shape)


cluster_model = FuzzyCluster(n_clusters=15)

membership = cluster_model.fit(embeddings)


print("Membership matrix shape:", membership.shape)


np.save("models/cluster_membership.npy", membership)
np.save("models/cluster_centers.npy", cluster_model.centers)


print("Clustering finished.")