"""Module contains the consistency tests of the discretizations."""

import numpy as np
import porepy as pp
import pytest
import sympy as sp

import pygeon as pg


@pytest.mark.parametrize(
    "discr_class",
    [
        pg.Lagrange1,
        pg.Lagrange2,
        pg.PwLinears,
        pg.PwQuadratics,
        pg.VecPwLinears,
        pg.VecPwQuadratics,
        pg.RT0,
        pg.BDM1,
        pg.VecLagrange1,
        pg.VecLagrange2,
    ],
)
def test_broken_directional_derivative(discr_class, tilted_sd):
    # With u in the space and beta constant, both in the ambient coordinates,
    # beta . grad u on the grid is (P beta) . grad u, with P the projection on the
    # plane of the grid, for each component of u in the plane: a polynomial of one
    # order less, interpolated exactly by the piecewise polynomials of that order
    sd = tilted_sd
    P = sd.rotation_matrix.T @ sd.rotation_matrix
    discr = discr_class("test")
    k = discr.poly_order

    x, y, z = pg.exact.coordinates()
    if discr_class is pg.RT0:
        u = [0.3 + 1.5 * x, -0.7 + 1.5 * y, 1.1 + 1.5 * z]
    else:
        u = [(1 + x + 2 * y + z) ** k, (2 - x + y - z) ** k, (x - y + 2 * z) ** k]
    beta = np.array([1.0, 2.0, 3.0])
    f = [sum(b * g for b, g in zip(P @ beta, pg.exact.gradient(u_i))) for u_i in u]
    if discr.tensor_order == pg.SCALAR:
        u_ex, f_ex = u[0], f[0]
    else:
        u_ex, f_ex = sp.Matrix(u), sp.Matrix(f)

    low = pg.get_PwPolynomials(k - 1, discr.tensor_order)("test")
    u_h = discr.interpolate(sd, pg.exact.to_callable(u_ex))
    f_h = low.interpolate(sd, pg.exact.to_callable(f_ex))
    vector_field = np.tile(beta.reshape((-1, 1)), sd.num_cells)

    dir_der = discr.assemble_broken_directional_derivative(sd, vector_field)
    assert np.allclose(dir_der @ u_h, f_h)


def test_cochain_property(discr, unit_sd):
    if isinstance(discr, (pg.NedelecR0, pg.NedelecF1)) and unit_sd.dim == 1:
        pytest.skip("No Nedelec spaces in 1D")

    unit_sd.compute_geometry()

    Diff = discr.assemble_diff_matrix(unit_sd)
    range_discr = discr.get_range_discr_class(unit_sd.dim)(discr.keyword)
    range_Diff = range_discr.assemble_diff_matrix(unit_sd)

    prod = range_Diff @ Diff
    assert np.allclose(prod.data, 0)


def test_eval_at_cc(discr, unit_sd):
    Pi_child = discr.eval_at_cell_centers(unit_sd)
    Pi_super = pg.Discretization.eval_at_cell_centers(discr, unit_sd)

    assert np.allclose((Pi_child - Pi_super).data, 0)


@pytest.mark.parametrize(
    "discr_class",
    [
        pg.Lagrange1,
        pg.Lagrange2,
        pg.PwConstants,
        pg.PwLinears,
        pg.PwQuadratics,
        pg.RT0,
        pg.BDM1,
        pg.RT1,
        pg.VecLagrange1,
        pg.VecLagrange2,
        pg.VecPwConstants,
        pg.VecPwLinears,
        pg.VecPwQuadratics,
        pg.VecVLagrange1,
        pg.MatLagrange1,
        pg.MatPwConstants,
        pg.MatPwLinears,
        pg.MatPwQuadratics,
        pg.SymMatPwConstants,
        pg.SymMatPwLinears,
        pg.SymMatPwQuadratics,
        pg.VecRT0,
        pg.VecBDM1,
        pg.VecRT1,
        pg.VLagrange1,
        pg.VRT0,
        pg.VecVRT0,
    ],
)
@pytest.mark.parametrize("tilted", [False, True])
def test_interpolate_and_eval(discr_class, field, tilted, unit_sd, tilted_sd):
    # The functions are given in the ambient coordinates, and their evaluation at the
    # cell centers is in the ambient coordinates as well, projected on the plane of
    # the grid: f for a scalar, P f for a vector and P F P for a matrix
    sd = tilted_sd if tilted else unit_sd
    if discr_class in (pg.RT1, pg.VecRT1) and tilted and sd.dim < 3:
        # TODO: RT1 evaluates its basis and interpolates the cell dofs with the
        # ambient components, so that it fails on grids out of the coordinate planes,
        # see #341
        pytest.xfail("RT1 is not yet supported on tilted grids")
    P = sd.rotation_matrix.T @ sd.rotation_matrix
    discr = discr_class("test")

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


def rotate(sd: pg.Grid) -> tuple[np.ndarray, pg.Grid]:
    """The rotation Q by pi / 3 about (1, 2, 3) and the grid rotated by it."""
    Q = pp.map_geometry.rotation_matrix(np.pi / 3, np.array([1.0, 2.0, 3.0]))
    rotated_sd = sd.copy(keep_history=False)
    rotated_sd.nodes = Q @ rotated_sd.nodes
    rotated_sd.compute_geometry()
    return Q, rotated_sd


@pytest.mark.parametrize(
    "discr_class, method",
    [
        (pg.RT0, "assemble_mass_matrix"),
        (pg.RT0, "assemble_lumped_matrix"),
        (pg.BDM1, "assemble_mass_matrix"),
        (pg.BDM1, "assemble_lumped_matrix"),
        (pg.VRT0, "assemble_mass_matrix"),
    ],
)
def test_mass_matrices_are_invariant_under_rotation(discr_class, method, unit_sd):
    # The dofs are the fluxes through the faces, which do not change when the grid is
    # rotated by Q and a tensor K, given in the ambient coordinates, to Q K Q^T: the
    # matrices coincide
    Q, rotated_sd = rotate(unit_sd)
    discr = discr_class("test")

    K = np.array([[3.0, 1.0, 0.5], [1.0, 2.0, 0.3], [0.5, 0.3, 1.0]])

    matrices = []
    for sd, K_sd in ((unit_sd, K), (rotated_sd, Q @ K @ Q.T)):
        param = {pg.SECOND_ORDER_TENSOR: pg.constant_tensor(sd.num_cells, K_sd)}
        data = pp.initialize_data({}, "test", param)
        matrices.append(getattr(discr, method)(sd, data))

    assert np.allclose((matrices[0] - matrices[1]).data, 0)


@pytest.mark.parametrize(
    "discr_class, method",
    [
        (pg.VecRT0, "assemble_mass_matrix_elasticity"),
        (pg.VecRT0, "assemble_lumped_matrix_elasticity"),
        (pg.VecRT0, "assemble_mass_matrix_cosserat"),
        (pg.VecRT0, "assemble_lumped_matrix_cosserat"),
        (pg.VecBDM1, "assemble_mass_matrix_elasticity"),
        (pg.VecBDM1, "assemble_lumped_matrix_elasticity"),
    ],
)
def test_inner_products_are_invariant_under_rotation(
    discr_class, method, field, unit_sd
):
    # The dofs are the components of the rows of the tensor along the rows of
    # sd.rotation_matrix, which change when the grid is rotated by Q, so that the
    # matrices differ. Rotating a tensor field F to Q F(Q^T x) Q^T, the inner products
    # of the interpolants do not change, since all the data are given in the ambient
    # coordinates
    if "cosserat" in method and unit_sd.dim == 1:
        pytest.skip("No Cosserat in 1D")

    Q_np, rotated_sd = rotate(unit_sd)
    Q = sp.Matrix(Q_np)
    discr = discr_class("test")

    x = sp.Matrix(pg.exact.coordinates())
    rotate_x = dict(zip(x, Q.T * x))
    u_rot = Q * field.subs(rotate_x, simultaneous=True) * Q.T
    lame = {pg.LAME_MU: 0.7, pg.LAME_LAMBDA: 1.3, pg.LAME_MU_COSSERAT: 0.4}
    data = pp.initialize_data({}, "test", lame)

    energies = []
    for sd, u_ex in zip((unit_sd, rotated_sd), (field, u_rot)):
        u_h = discr.interpolate(sd, pg.exact.to_callable(u_ex))
        energies.append(u_h @ getattr(discr, method)(sd, data) @ u_h)

    assert np.isclose(*energies)
