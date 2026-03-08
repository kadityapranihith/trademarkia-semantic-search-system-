import numpy as np
import skfuzzy as fuzz


class FuzzyCluster:

    def __init__(self, n_clusters=15):
        self.n_clusters = n_clusters
        self.centers = None
        self.membership = None

    def fit(self, embeddings):

        print("Running fuzzy clustering...")

        # scikit-fuzzy expects features × samples
        data = embeddings.T

        centers, membership, _, _, _, _, _ = fuzz.cluster.cmeans(
            data,
            c=self.n_clusters,
            m=2,
            error=0.005,
            maxiter=1000
        )

        self.centers = centers
        self.membership = membership

        return membership

    def get_dominant_cluster(self, doc_index):

        return np.argmax(self.membership[:, doc_index])