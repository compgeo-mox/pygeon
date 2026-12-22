"""Module contains general tests for symmetric matrix L2 discretizations."""

import numpy as np
import pytest

import pygeon as pg


@pytest.fixture(
    params=[pg.SymMatPwConstants, pg.SymMatPwLinears, pg.SymMatPwQuadratics]
)
def discr(request: pytest.FixtureRequest) -> pg.Discretization:
    return request.param("test")


def test_symmetrizing_matrix_is_left_inverse(discr, unit_sd):
    sym = discr.assemble_symmetrizing_matrix(unit_sd)
    proj = discr.proj_to_PwPolynomials(unit_sd)

    np.testing.assert_allclose((sym @ proj).toarray(), np.eye(discr.ndof(unit_sd)))


def test_assemble_symmetrizing_matrix_0d(discr, ref_sd_0d):
    with pytest.raises(ValueError):
        discr.assemble_symmetrizing_matrix(ref_sd_0d)


def test_interpolate_takes_symmetric_part(discr, unit_sd):
    # A linear matrix function that is not symmetric, and its symmetric part
    A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
    func = lambda x: A[:, :, None] * (1 + x[0])
    func_sym = lambda x: (A + A.T)[:, :, None] / 2 * (1 + x[0])

    proj = discr.proj_to_PwPolynomials(unit_sd)
    interp = proj @ discr.interpolate(unit_sd, func)

    mat_discr = pg.get_PwPolynomials(discr.poly_order, pg.MATRIX)("test")
    known = mat_discr.interpolate(unit_sd, func_sym)

    np.testing.assert_allclose(interp, known, atol=1e-12)
