import numpy as np
import pytest
import torch

from fashion_style import generative as G
from fashion_style.data import make_synthetic


def test_vae_forward_shapes():
    m = G.VAE(latent=4)
    xh, mu, lv = m(torch.rand(5, 784))
    assert xh.shape == (5, 784)
    assert mu.shape == (5, 4) and lv.shape == (5, 4)


def test_cgan_samples_are_labelled_and_in_range():
    X, y = make_synthetic(200)
    gen = G.train_cgan(X, y, epochs=1)
    S, ys = G.sample_cgan(gen, n_per_class=3)
    assert S.shape == (30, 784)
    assert S.min() >= 0 and S.max() <= 1
    assert sorted(set(ys.tolist())) == list(range(10))


def test_frechet_distance_is_zero_for_identical_features():
    f = np.random.default_rng(0).normal(size=(100, 8))
    assert G.frechet_distance(f, f) == pytest.approx(0.0, abs=1e-4)
