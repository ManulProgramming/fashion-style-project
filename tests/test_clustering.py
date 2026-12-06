import numpy as np
from sklearn.decomposition import PCA

from fashion_style import clustering as C
from fashion_style.data import make_synthetic


def _Z():
    X, y = make_synthetic(300)
    return PCA(10, random_state=0).fit_transform(X), y


def test_choose_k_reports_three_criteria():
    Z, _ = _Z()
    res = C.choose_k(Z, k_range=range(2, 6))
    assert set(res["chosen"]) == {"elbow", "silhouette", "davies_bouldin"}
    assert len(res["table"]) == 4


def test_bootstrap_stability_is_a_valid_ari():
    Z, _ = _Z()
    labels = C.kmeans_labels(Z, 4)
    res = C.bootstrap_stability(Z, labels, lambda A: C.kmeans_labels(A, 4), n_boot=3)
    assert -1.0 <= res["ari_mean"] <= 1.0
    assert res["n_boot"] == 3


def test_null_model_returns_verdict():
    Z, y = _Z()
    res = C.null_model_check(Z, 4, n_runs=2)
    assert res["verdict"] in {"structure beyond null", "indistinguishable from null"}
    profiles = C.cluster_profiles(C.kmeans_labels(Z, 4), y, [str(i) for i in range(10)])
    assert len(profiles) == 4
