"""Data loading. Fashion-MNIST comes from OpenML and is cached locally; tests use make_synthetic."""
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from .config import DATA_DIR


def load_fashion_mnist(n_samples=None, seed=42, data_dir=DATA_DIR):
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / "fashion_mnist.npz"
    if cache.exists():
        d = np.load(cache)
        X, y = d["X"], d["y"]
    else:
        bunch = fetch_openml("Fashion-MNIST", version=1, as_frame=False, parser="auto")
        X = bunch.data.astype(np.float32) / 255.0
        y = bunch.target.astype(np.int64)
        np.savez_compressed(cache, X=X, y=y)
    if n_samples and n_samples < len(X):
        idx = np.random.default_rng(seed).choice(len(X), n_samples, replace=False)
        X, y = X[idx], y[idx]
    return X, y


def train_test_split_fixed(X, y, seed=42, test_size=0.2):
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def make_synthetic(n=600, seed=0):
    """Small offline dataset with 10 clustered classes, used by the tests and the smoke run."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, n)
    centers = rng.normal(0, 1, (10, 784)).astype(np.float32)
    X = np.clip(0.5 + 0.2 * centers[y] + 0.1 * rng.normal(size=(n, 784)), 0, 1).astype(np.float32)
    return X, y
