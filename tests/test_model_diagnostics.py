import numpy as np
import pytest

from src.models.diagnostics import capture_at_capacity


def test_ties_use_random_expectation():
    target = np.array([0, 1, 0, 1])
    assert capture_at_capacity(target, np.ones(4), .5) == pytest.approx(.5)
    assert capture_at_capacity(target, np.array([0, .5, .5, 1]), .5) == pytest.approx(.75)
