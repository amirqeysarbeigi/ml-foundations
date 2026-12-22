import numpy as np
import torch
from compare import compare
from digits import make, split
from methods import cost_gradient, estimate, features, frequencies


def test_mle():
    result = estimate([90, 90, 90, 90])
    assert abs(result["mle"] - 90) < 1 and result["map"] <= result["mle"]


def test_logistic():
    x = np.array([[1.0, 2.0], [-3.0, 2.0]])
    y = np.array([1, 0])
    w = np.array([0.2, -0.1])
    _, g, _ = cost_gradient(x, y, w, 0.0)
    for i in range(2):
        h = np.eye(2)[i] * 1e-6
        d = (cost_gradient(x, y, w + h, 0)[0] - cost_gradient(x, y, w - h, 0)[0]) / 2e-6
        np.testing.assert_allclose(d, g[i])
    assert np.isfinite(cost_gradient(x, y, w * 1e6, 0.0)[0])


def test_vocabulary():
    counts = frequencies(["abc", "def"], [1, 0])
    v = features(["unseen", "abc"], counts)
    assert v.tolist() == [[0.0, 0.0], [0.0, 1.0]]
    assert "unseen" not in counts[0] and "unseen" not in counts[1]


def test_splits():
    a, b = split(np.repeat(np.arange(10), 10))
    assert len(b) == 20 and not set(a) & set(b)


def test_mnist_models():
    for kind in ("baseline", "l2", "batch_norm", "dropout"):
        assert make(kind)(torch.zeros(2, 28, 28)).shape == (2, 10)


def test_repeated():
    assert compare(2) == compare(2)
