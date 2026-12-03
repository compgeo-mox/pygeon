"""Module contains specific tests for the matrix piecewise monomials."""

import numpy as np

import pygeon as pg


def test_matrix_constants(unit_poly_sd):
    discr = pg.MatPwMConstants()
    assert discr.ndof(unit_poly_sd) == unit_poly_sd.num_cells * unit_poly_sd.dim**2


def check_broken_grad_of_linears(sd: pg.Grid) -> None:
    discr = pg.MatPwMConstants()
    vlag = pg.VecVLagrange1()

    assert isinstance(vlag.get_broken_grad_discr()(), pg.MatPwMConstants)

    # A linear field with a full, non-symmetric gradient
    grad = np.array([[1.0, 2.0, -1.0], [3.0, -1.0, 0.5], [-2.0, 0.5, 4.0]])
    shift = np.array([[0.3], [-0.2], [0.1]])

    u = vlag.interpolate(sd, lambda x: grad @ x + shift)
    grad_u = vlag.assemble_broken_grad_matrix(sd) @ u
    vals = discr.eval_at_cell_centers(sd) @ grad_u

    P = sd.rotation_matrix.T @ sd.rotation_matrix

    known = np.repeat((P @ grad @ P).ravel(), sd.num_cells)
    err = np.abs(vals - known).max()
    assert np.allclose(vals, known), f"Broken gradient differs from P grad P by {err}"


def test_broken_grad_of_linears(unit_cart_sd):
    check_broken_grad_of_linears(unit_cart_sd)


def test_broken_grad_of_linears_tilted(tilted_sd):
    check_broken_grad_of_linears(tilted_sd)
