"""Unsupervised learning: dimensionality reduction, clustering, choice of k, stability and a null model."""
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score

from .config import N_BOOTSTRAP, SEED


def silhouette(Z, labels, seed=SEED):
    return float(silhouette_score(Z, labels, sample_size=min(3000, len(Z)), random_state=seed))


def tsne_perplexity_sweep(Z, perplexities=(5, 30, 50), seed=SEED):
    """Embed the same points at several perplexities so the picture can be compared."""
    return {p: TSNE(n_components=2, perplexity=p, init="pca", learning_rate="auto",
                    random_state=seed).fit_transform(Z) for p in perplexities}


def kmeans_labels(Z, k, seed=SEED):
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)


def agglomerative_labels(Z, k, seed=SEED):
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)


def choose_k(Z, k_range=range(2, 13), seed=SEED):
    """Pick k by three criteria: elbow (max curvature of inertia), silhouette (max), Davies-Bouldin (min)."""
    ks = list(k_range)
    inertia, sil, db = [], [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        inertia.append(float(km.inertia_))
        sil.append(silhouette(Z, km.labels_, seed))
        db.append(float(davies_bouldin_score(Z, km.labels_)))
    inertia = np.asarray(inertia)
    curvature = inertia[:-2] - 2 * inertia[1:-1] + inertia[2:]   # centred on ks[1:-1]
    chosen = {
        "elbow": ks[1 + int(np.argmax(curvature))],
        "silhouette": ks[int(np.argmax(sil))],
        "davies_bouldin": ks[int(np.argmin(db))],
    }
    table = [{"k": k, "inertia": i, "silhouette": s, "davies_bouldin": d}
             for k, i, s, d in zip(ks, inertia, sil, db)]
    return {"chosen": chosen, "table": table}


def _assign_to_centroids(Z, Zb, lb):
    """Give every point the label of the nearest centroid built from a bootstrap clustering."""
    cents = np.stack([Zb[lb == c].mean(axis=0) for c in np.unique(lb)])
    d = (Z ** 2).sum(1)[:, None] - 2 * Z @ cents.T + (cents ** 2).sum(1)[None, :]
    return d.argmin(axis=1)


def bootstrap_stability(Z, labels_full, cluster_fn, n_boot=N_BOOTSTRAP, seed=SEED):
    """Adjusted Rand Index between the full-data clustering and each bootstrap clustering."""
    rng = np.random.default_rng(seed)
    aris = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(Z), len(Z))
        lb = cluster_fn(Z[idx])
        aris.append(adjusted_rand_score(labels_full, _assign_to_centroids(Z, Z[idx], lb)))
    aris = np.asarray(aris)
    return {"ari_mean": float(aris.mean()), "ari_std": float(aris.std(ddof=1)), "n_boot": n_boot}


def null_model_check(Z, k, n_runs=5, seed=SEED):
    """Trap: Gaussian data with the same mean and covariance has no cluster structure by construction.
    If the silhouette on the real data is no better than on the null, the clusters are not evidence of structure."""
    rng = np.random.default_rng(seed)
    mu, cov = Z.mean(axis=0), np.cov(Z, rowvar=False)
    real, null = [], []
    for r in range(n_runs):
        Zn = rng.multivariate_normal(mu, cov, size=len(Z))
        real.append(silhouette(Z, kmeans_labels(Z, k, seed + r), seed + r))
        null.append(silhouette(Zn, kmeans_labels(Zn, k, seed + r), seed + r))
    real, null = np.asarray(real), np.asarray(null)
    gap = float(real.mean() - null.mean())
    verdict = "structure beyond null" if gap > 2 * null.std() else "indistinguishable from null"
    return {"real_silhouette_mean": float(real.mean()), "real_silhouette_std": float(real.std()),
            "null_silhouette_mean": float(null.mean()), "null_silhouette_std": float(null.std()),
            "gap": gap, "verdict": verdict}


def cluster_profiles(labels, y, class_names):
    profiles = []
    for c in np.unique(labels):
        m = labels == c
        counts = np.bincount(y[m], minlength=len(class_names))
        order = np.argsort(-counts)[:2]
        share = counts[order] / m.sum()
        profiles.append({"cluster": int(c), "size": int(m.sum()),
                         "top_classes": [{"name": class_names[i], "share": round(float(s), 3)}
                                         for i, s in zip(order, share)]})
    return profiles


def describe_profile(p):
    top = p["top_classes"]
    return (f"Cluster {p['cluster']} ({p['size']} items) is mostly {top[0]['name']} "
            f"({top[0]['share']:.0%}), with {top[1]['name']} next ({top[1]['share']:.0%}).")
