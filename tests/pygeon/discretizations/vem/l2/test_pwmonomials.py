"""Module contains specific tests for the piecewise monomials."""

import numpy as np
import porepy as pp
import pytest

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


def test_quadratics_on_simplices(unit_sd):
    # On simplices the space is the one of PwQuadratics, so that a quadratic function
    # and its gradient have the same norms
    sd = unit_sd
    fun = lambda x: 1 + x[0] - 2 * x[0] ** 2 + 3 * x[0] * x[1] + x[1] ** 2 - x[2] ** 2

    norms = []
    for discr, grad_discr in (
        (pg.PwMQuadratics(), pg.VecPwMLinears()),
        (pg.PwQuadratics(), pg.VecPwLinears()),
    ):
        u = discr.interpolate(sd, fun)
        grad = discr.assemble_broken_grad_matrix(sd) @ u
        norm_u = u @ discr.assemble_mass_matrix(sd) @ u
        norm_grad = grad @ grad_discr.assemble_mass_matrix(sd) @ grad
        norms.append([norm_u, norm_grad])

    assert np.allclose(norms[0], norms[1]), f"Norms {norms[0]} != {norms[1]}"


def test_quadratics_on_polygons(unit_poly_sd):
    # A quadratic function is interpolated exactly: its value at the cell centers and
    # its gradient, a linear vector field, are exact
    sd = unit_poly_sd
    discr = pg.PwMQuadratics()
    interp = discr.interpolate(sd, lambda x: 1 + x[0] * x[1] - 2 * x[1] ** 2)

    at_centers = discr.eval_at_cell_centers(sd) @ interp
    x, y, _ = sd.cell_centers
    known = 1 + x * y - 2 * y**2
    assert np.allclose(at_centers, known), f"Values {at_centers} != {known}"

    grad = discr.assemble_broken_grad_matrix(sd) @ interp
    grad_fun = lambda x: np.array([x[1], x[0] - 4 * x[1], 0 * x[0]])
    known = pg.VecPwMLinears().interpolate(sd, grad_fun)
    assert np.allclose(grad, known), f"Gradient {grad} != {known}"


def test_monomial_products_of_quadratics(ref_square):
    # On the unit square, with diameter sqrt(2) and the monomials 1, x, y, x^2, xy, y^2
    # centered and scaled, the integrals of x^2, x^4 and x^2 y^2 are 1/24, 1/320 and
    # 1/576, and the ones with an odd power are zero
    products = pg.PwMQuadratics().compute_monomial_products(ref_square)[:, :, 0]
    a, b, c = 1 / 24, 1 / 320, 1 / 576
    known = [
        [1, 0, 0, a, 0, a],
        [0, a, 0, 0, 0, 0],
        [0, 0, a, 0, 0, 0],
        [a, 0, 0, b, 0, c],
        [0, 0, 0, 0, c, 0],
        [a, 0, 0, c, 0, b],
    ]
    assert np.allclose(products, known), f"Products {products} != {known}"


def test_proj_of_quadratics_to_linears(ref_square):
    # With the same monomials, x^2 and y^2 are orthogonal to x and y, so that they are
    # projected to their mean, and xy to zero
    proj = pg.PwMQuadratics().proj_to_lower_PwPolynomials(ref_square).toarray()
    known = [
        [1, 0, 0, 1 / 24, 0, 1 / 24],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
    ]
    assert np.allclose(proj, known), f"Projection {proj} != {known}"


def test_quadratics_on_cartesian_grids(unit_cart_sd):
    # The interpolation and the gradient are exact also on squares and hexahedra
    sd = unit_cart_sd
    discr = pg.PwMQuadratics()
    fun = lambda x: 1 + x[0] ** 2 - x[0] * x[1] + 2 * x[1] * x[2]
    interp = discr.interpolate(sd, fun)

    at_centers = discr.eval_at_cell_centers(sd) @ interp
    known = fun(sd.cell_centers)
    assert np.allclose(at_centers, known), f"Values {at_centers} != {known}"

    grad = discr.assemble_broken_grad_matrix(sd) @ interp
    grad_fun = lambda x: np.array([2 * x[0] - x[1], 2 * x[2] - x[0], 2 * x[1]])
    known = pg.VecPwMLinears().interpolate(sd, grad_fun)
    assert np.allclose(grad, known), f"Gradient {grad} != {known}"

    # The projection to the linears has the same products with the linear monomials
    linears = pg.PwMLinears()
    proj = discr.proj_to_lower_PwPolynomials(sd) @ interp
    products = linears.assemble_mass_matrix(sd) @ proj
    known = (discr.assemble_mass_matrix(sd) @ interp)[: linears.ndof(sd)]
    assert np.allclose(products, known), f"Products {products} != {known}"


def test_constants(unit_poly_sd):
    # The degrees of freedom are the integrals over the cells, as in PwConstants
    sd = unit_poly_sd
    discr = pg.PwMConstants()
    cells = np.arange(sd.num_cells)

    vals = discr.eval_at_coords(sd, sd.cell_centers, cells)
    known = [1 / sd.cell_volumes]
    assert np.allclose(vals, known), f"Values {vals} != {known}"

    for method in ["assemble_mass_matrix", "eval_at_cell_centers"]:
        A = getattr(discr, method)(sd).toarray()
        A_known = getattr(pg.PwConstants(), method)(sd).toarray()
        assert np.allclose(A, A_known), f"{method}: {A} != {A_known}"


@pytest.mark.parametrize(
    "discr_class", [pg.PwMConstants, pg.PwMLinears, pg.PwMQuadratics]
)
def test_mass_matrix_with_small_weight(discr_class, unit_poly_sd):
    # The entries of the cells with a very small weight are not removed: the diagonal
    # scales with the weight of the cell
    sd = unit_poly_sd
    discr = discr_class("test")
    weight = np.ones(sd.num_cells)
    weight[0] = 1e-14
    data = pp.initialize_data({}, "test", {pg.WEIGHT: weight})

    diagonal = discr.assemble_mass_matrix(sd, data).diagonal()
    num_monomials = discr.ndof_per_element(sd.dim)
    known = discr.assemble_mass_matrix(sd).diagonal() * np.tile(weight, num_monomials)
    assert np.allclose(diagonal / known, 1), f"Diagonal {diagonal} != {known}"
