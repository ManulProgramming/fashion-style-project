import numpy as np

from fashion_style.data import make_synthetic, train_test_split_fixed


def test_synthetic_shapes_and_range():
    X, y = make_synthetic(200)
    assert X.shape == (200, 784)
    assert y.shape == (200,)
    assert X.min() >= 0 and X.max() <= 1


def test_split_is_seeded_and_stratified():
    X, y = make_synthetic(200)
    a = train_test_split_fixed(X, y, seed=1)
    b = train_test_split_fixed(X, y, seed=1)
    assert len(a[1]) == 40
    assert np.array_equal(a[1], b[1])
