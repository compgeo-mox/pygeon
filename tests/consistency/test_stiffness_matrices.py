"""Module contains the consistency tests of the stiffness matrices."""

import numpy as np
import pytest


def test_stiffness_consistency(discr, unit_sd):
    # Without data, the stiffness matrix is the grad-grad matrix, assembled from the
    # broken gradient
    if not hasattr(discr, "assemble_grad_grad_matrix"):
        pytest.skip(f"{type(discr).__name__} has no grad-grad matrix")

    stiff = discr.assemble_stiff_matrix(unit_sd)
    grad_grad = discr.assemble_grad_grad_matrix(unit_sd)

    diff = stiff - grad_grad
    assert np.allclose(diff.data, 0), (
        f"Stiffness and grad-grad differ by {abs(diff).max()}"
    )
