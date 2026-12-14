"""Module contains the consistency tests of the evaluation at the cell centers."""

import numpy as np
import pytest

import pygeon as pg


def test_eval_at_cc(discr, unit_sd):
    # The evaluation implemented by the class agrees with the one of the base class,
    # which projects to the piecewise polynomials and evaluates them there
    if type(discr).eval_at_cell_centers is pg.Discretization.eval_at_cell_centers:
        pytest.skip(f"{type(discr).__name__} uses the evaluation of the base class")
    if discr.get_PwPolynomials(discr.poly_order, discr.tensor_order) is type(discr):
        pytest.skip(f"{type(discr).__name__} is its own piecewise polynomial space")
    if isinstance(discr, pg.VBDM1):
        pytest.skip("No evaluation at the cell centers")

    Pi_child = discr.eval_at_cell_centers(unit_sd)
    Pi_super = pg.Discretization.eval_at_cell_centers(discr, unit_sd)

    assert np.allclose((Pi_child - Pi_super).data, 0)


@pytest.mark.parametrize("tilted", [False, True])
def test_interpolate_and_eval(discr, field, tilted, unit_sd, tilted_sd):
    # The functions are given in the ambient coordinates, and their evaluation at the
    # cell centers is in the ambient coordinates as well, projected on the plane of
    # the grid: f for a scalar, P f for a vector and P F P for a matrix
    if isinstance(discr, pg.VBDM1):
        pytest.skip("No evaluation at the cell centers")

    sd = tilted_sd if tilted else unit_sd
    P = sd.rotation_matrix.T @ sd.rotation_matrix

    func = pg.exact.to_callable(field)
    match discr.tensor_order:
        case pg.SCALAR:
            known = func(sd.cell_centers)
        case pg.VECTOR:
            known = P @ func(sd.cell_centers)
        case pg.MATRIX:
            known = np.einsum("ij,jkc,kl->ilc", P, func(sd.cell_centers), P)

    eval_h = discr.eval_at_cell_centers(sd) @ discr.interpolate(sd, func)
    assert np.allclose(eval_h, known.reshape((-1, sd.num_cells)).ravel())
