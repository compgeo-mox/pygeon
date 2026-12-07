"""Module contains tests for the set membership utilities."""

import numpy as np

from pygeon.utils.set_membership import match_coordinates


def test_match_coordinates():
    # The columns of b are the ones of a in a different order, up to rounding errors.
    # They share some coordinates, so that all of them are needed for the match
    a = np.array([[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]])
    b = a[:, [2, 0, 3, 1]] + 1e-14

    np.testing.assert_array_equal(match_coordinates(a, b), [1, 3, 0, 2])
