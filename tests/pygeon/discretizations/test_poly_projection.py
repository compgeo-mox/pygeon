"""Module contains general tests for polynomials projection."""

import numpy as np
import pytest
import scipy.sparse as sps

import pygeon as pg


@pytest.mark.parametrize("tensor_order", [0, 1, 2])
def test_up_and_down_projection(tensor_order, unit_sd):
    discr_0 = pg.get_PwPolynomials(0, tensor_order)("test")
    discr_1 = pg.get_PwPolynomials(1, tensor_order)("test")

    Pi_up = pg.proj_to_PwPolynomials(discr_0, unit_sd, 1)
    Pi_down = pg.proj_to_PwPolynomials(discr_1, unit_sd, 0)

    Identity = Pi_down @ Pi_up
    I_known = sps.eye_array(Identity.shape[0])

    assert np.allclose((Identity - I_known).data, 0)


def test_faulty_input_pwp():
    with pytest.raises(KeyError):
        pg.get_PwPolynomials(-1, 0)


def test_unsupported_order():
    with pytest.raises(KeyError, match="Unsupported polynomial order 2"):
        pg.get_PwMonomials(2, pg.SCALAR)
