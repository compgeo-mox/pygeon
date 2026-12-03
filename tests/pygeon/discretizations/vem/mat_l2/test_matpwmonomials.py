"""Module contains specific tests for the matrix piecewise monomials."""

import numpy as np

import pygeon as pg


def test_matrix_constants(unit_poly_sd):
    discr = pg.MatPwMConstants()

    assert isinstance(discr.base_discr, pg.VecPwMConstants), (
        f"Base discretization is {type(discr.base_discr).__name__}, not VecPwMConstants"
    )
    ndof, known = discr.ndof(unit_poly_sd), pg.MatPwConstants().ndof(unit_poly_sd)
    assert ndof == known, f"{ndof} dofs, expected {known}"


def test_broken_grad_of_linears(ref_octagon):
    # The broken gradient of the vector virtual Lagrange1 maps to the matrix piecewise
    # constant monomials, and is exact for linear fields
    discr = pg.MatPwMConstants()
    vlag = pg.VecVLagrange1()

    def func(x):
        return np.array([x[0] + 2 * x[1], 3 * x[0] - x[1], 0 * x[0]])

    grad = np.array([[1, 2, 0], [3, -1, 0], [0, 0, 0]])

    assert isinstance(vlag.get_broken_grad_discr()(), pg.MatPwMConstants)

    u = vlag.interpolate(ref_octagon, func)
    grad_u = vlag.assemble_broken_grad_matrix(ref_octagon) @ u
    vals = discr.eval_at_cell_centers(ref_octagon) @ grad_u

    known = np.repeat(grad.ravel(), ref_octagon.num_cells)
    assert np.allclose(vals, known)
