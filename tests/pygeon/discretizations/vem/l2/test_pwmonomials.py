"""Module contains specific tests for the piecewise monomials."""

import numpy as np
import porepy as pp

import pygeon as pg


def test_linears(unit_poly_sd):
    # A linear function is interpolated exactly: its value at the cell centers and its
    # integral over the cells, the projection to the constants, are exact
    sd = unit_poly_sd
    discr = pg.PwMLinears()
    fun = lambda x: 1 + 2 * x[0] - x[1]
    interp = discr.interpolate(sd, fun)

    at_centers = discr.eval_at_cell_centers(sd) @ interp
    known = fun(sd.cell_centers)
    assert np.allclose(at_centers, known), f"Values {at_centers} != {known}"

    integrals = discr.proj_to_lower_PwPolynomials(sd) @ interp
    known = known * sd.cell_volumes
    assert np.allclose(integrals, known), f"Integrals {integrals} != {known}"


def test_eval_at_coords(unit_poly_sd):
    # The monomials are 1 and the distances from the cell center over the diameter
    sd = unit_poly_sd
    cells = np.arange(sd.num_cells)
    shift = np.array([[0.1], [-0.2], [0]])

    vals = pg.PwMLinears().eval_at_coords(sd, sd.cell_centers + shift, cells)
    known = [
        np.ones(sd.num_cells),
        0.1 / sd.cell_diameters(),
        -0.2 / sd.cell_diameters(),
    ]
    assert np.allclose(vals, known), f"Values {vals} != {known}"


def test_compute_monomial_products(ref_square):
    # On the unit square, with diameter sqrt(2), the integral of ((x - 1/2) / d)^2 is
    # 1/24, and the monomials are orthogonal
    products = pg.PwMLinears().compute_monomial_products(ref_square)[:, :, 0]
    known = np.diag([1, 1 / 24, 1 / 24])
    assert np.allclose(products, known), f"Products {products} != {known}"


def test_mass_matrix_with_small_weight(unit_poly_sd):
    # The entries of the cells with a very small weight are not removed: the diagonal
    # scales with the weight of the cell
    sd = unit_poly_sd
    discr = pg.PwMLinears("test")
    weight = np.ones(sd.num_cells)
    weight[0] = 1e-14
    data = pp.initialize_data({}, "test", {pg.WEIGHT: weight})

    diagonal = discr.assemble_mass_matrix(sd, data).diagonal()
    num_monomials = discr.ndof_per_element(sd.dim)
    known = discr.assemble_mass_matrix(sd).diagonal() * np.tile(weight, num_monomials)
    assert np.allclose(diagonal / known, 1), f"Diagonal {diagonal} != {known}"
