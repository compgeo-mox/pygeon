"""Module contains the consistency tests of the differential operators."""

import numpy as np
import pytest
import sympy as sp

import pygeon as pg


def test_broken_directional_derivative(discr, field, tilted_sd):
    # With u in the space and beta constant, both in the ambient coordinates,
    # beta . grad u on the grid is (P beta) . grad u, with P the projection on the
    # plane of the grid, for each component of u in the plane: a polynomial of one
    # order less, interpolated exactly by the piecewise polynomials of that order
    if discr.tensor_order == pg.MATRIX:
        pytest.skip("Only implemented for scalar- and vector-valued discretizations")
    if discr.poly_order == 0:
        pytest.skip("No piecewise polynomials of negative order")

    sd = tilted_sd
    P = sd.rotation_matrix.T @ sd.rotation_matrix

    beta = np.array([1.0, 2.0, 3.0])
    beta_on_grid = P @ beta

    def directional_derivative(u: sp.Expr) -> sp.Expr:
        return sum(b * g for b, g in zip(beta_on_grid, pg.exact.gradient(u)))

    if discr.tensor_order == pg.SCALAR:
        f = directional_derivative(field)
    else:
        f = sp.Matrix([directional_derivative(u_i) for u_i in field])

    low = discr.get_PwPolynomials(discr.poly_order - 1, discr.tensor_order)("test")
    u_h = discr.interpolate(sd, pg.exact.to_callable(field))
    f_h = low.interpolate(sd, pg.exact.to_callable(f))
    vector_field = np.tile(beta[:, None], sd.num_cells)

    dir_der = discr.assemble_broken_directional_derivative(sd, vector_field)
    assert np.allclose(dir_der @ u_h, f_h)


def test_cochain_property(discr, unit_sd):
    try:
        range_discr = discr.get_range_discr_class(unit_sd.dim)(discr.keyword)
    except NotImplementedError:
        pytest.skip(f"No differential of {type(discr).__name__} in {unit_sd.dim}D")

    Diff = discr.assemble_diff_matrix(unit_sd)
    range_Diff = range_discr.assemble_diff_matrix(unit_sd)

    prod = range_Diff @ Diff
    assert np.allclose(prod.data, 0)
