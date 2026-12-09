import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from fashion_style import api
from fashion_style.data import make_synthetic


@pytest.fixture
def client(tmp_path, monkeypatch):
    X, _ = make_synthetic(200)
    pca = PCA(10, random_state=0).fit(X)
    km = KMeans(4, n_init=3, random_state=0).fit(pca.transform(X))
    path = tmp_path / "model.joblib"
    joblib.dump({"pca": pca, "kmeans": km, "version": "test"}, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    api._cache.clear()
    return TestClient(api.app)


def test_health_is_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_a_cluster(client):
    r = client.post("/predict", json={"pixels": [0.5] * 784})
    assert r.status_code == 200
    assert 0 <= r.json()["cluster_id"] < 4


def test_predict_rejects_wrong_length(client):
    r = client.post("/predict", json={"pixels": [0.5] * 10})
    assert r.status_code == 422


def test_predict_rejects_out_of_range_pixels(client):
    r = client.post("/predict", json={"pixels": [1.5] * 784})
    assert r.status_code == 422
