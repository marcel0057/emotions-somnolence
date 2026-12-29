import numpy as np
import pytest

from vigie.emotions import softmax


def test_softmax():
    p = softmax(np.array([1000.0, 1000.0]))
    assert p == pytest.approx([0.5, 0.5])
