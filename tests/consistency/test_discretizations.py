"""Module contains the consistency tests of the discretizations."""

import numpy as np
import porepy as pp
import pytest
import sympy as sp

import pygeon as pg

# The discretizations without a lumped mass matrix
no_lumped = (
    pg.PwMConstants,
    pg.PwMLinears,
    pg.VecPwMConstants,
    pg.VecPwMLinears,
    pg.MatPwMConstants,
    pg.VBDM1,
)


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

    low = pg.get_PwPolynomials(discr.poly_order - 1, discr.tensor_order)("test")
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


def test_eval_at_cc(discr, unit_sd):
    if isinstance(discr, pg.VBDM1):
        pytest.skip("No evaluation at the cell centers")

    Pi_child = discr.eval_at_cell_centers(unit_sd)
    Pi_super = pg.Discretization.eval_at_cell_centers(discr, unit_sd)

    assert np.allclose((Pi_child - Pi_super).data, 0)


def test_mass_matrix(discr, unit_sd):
    # The mass matrix is the one of the piecewise polynomials, after the projection
    if isinstance(discr, (pg.VRT0, pg.VecVRT0)):
        pytest.skip("The stabilization is not zero on simplices")

    M_child = discr.assemble_mass_matrix(unit_sd)
    M_super = pg.Discretization.assemble_mass_matrix(discr, unit_sd)

    assert np.allclose((M_child - M_super).data, 0)


def test_lumped_matrix(discr, unit_sd):
    # The lumped matrix is the one of the piecewise polynomials, after the projection
    if isinstance(discr, no_lumped):
        pytest.skip("No lumped mass matrix")
    if isinstance(discr, (pg.VDiscretization, pg.VecVRT0)):
        pytest.skip("No lumped mass matrix of the piecewise monomials")
    if isinstance(discr, (pg.RT0, pg.VecRT0, pg.NedelecR0)):
        pytest.skip("The lumped matrix is not the one of the piecewise polynomials")

    L_child = discr.assemble_lumped_matrix(unit_sd)
    L_super = pg.Discretization.assemble_lumped_matrix(discr, unit_sd)

    assert np.allclose((L_child - L_super).data, 0)


def test_lumped_consistency(discr, unit_sd):
    # The lumped and the full mass matrix give the same integrals of the constants
    if isinstance(discr, no_lumped):
        pytest.skip("No lumped mass matrix")
    if isinstance(discr, (pg.RT0, pg.VecRT0, pg.VecVRT0, pg.NedelecR0)):
        pytest.skip("The lumped matrix of the lowest order is not consistent")

    value_shape = (pg.AMBIENT_DIM,) * discr.tensor_order
    ones = discr.interpolate(unit_sd, lambda x: np.ones(value_shape + (x.shape[1],)))

    integral_L = discr.assemble_lumped_matrix(unit_sd) @ ones
    integral_M = discr.assemble_mass_matrix(unit_sd) @ ones

    assert np.allclose(integral_L, integral_M)


def test_stiffness_consistency(discr, unit_sd):
    # The stiffness matrix is the one of the broken gradient
    if not hasattr(discr, "assemble_grad_grad_matrix"):
        pytest.skip("No grad-grad matrix")

    stiff = discr.assemble_stiff_matrix(unit_sd)
    grad_grad = discr.assemble_grad_grad_matrix(unit_sd)

    assert np.allclose((stiff - grad_grad).data, 0)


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


def test_inner_products_are_invariant_under_rotation(discr, field, unit_sd, request):
    # Rotating the grid by Q, a field f to f(Q^T x), Q f(Q^T x) or Q f(Q^T x) Q^T for
    # a scalar, a vector or a matrix, and the tensor K to Q K Q^T, the inner products
    # of the interpolants do not change, since all the data are given in the ambient
    # coordinates. The matrices themselves change, unless the dofs do not depend on
    # the orientation of the grid, as the fluxes of the H(div) spaces
    if isinstance(discr, pg.VBDM1):
        request.applymarker(
            pytest.mark.xfail(reason="Wrong on grids out of the xy plane, see #391")
        )

    # The inner products of the discretization, without the ones not implemented
    methods = [
        "assemble_mass_matrix",
        "assemble_lumped_matrix",
        "assemble_mass_matrix_elasticity",
        "assemble_lumped_matrix_elasticity",
        "assemble_mass_matrix_cosserat",
        "assemble_lumped_matrix_cosserat",
    ]
    methods = [method for method in methods if hasattr(discr, method)]
    if isinstance(discr, no_lumped):
        methods = [method for method in methods if "lumped" not in method]
    if unit_sd.dim == 1:
        methods = [method for method in methods if "cosserat" not in method]

    Q = pp.map_geometry.rotation_matrix(np.pi / 3, np.array([1.0, 2.0, 3.0]))
    rotated_sd = unit_sd.copy(keep_history=False)
    rotated_sd.nodes = Q @ rotated_sd.nodes
    rotated_sd.compute_geometry()

    # The field and the field rotated with Q
    func = pg.exact.to_callable(field)
    match discr.tensor_order:
        case pg.SCALAR:
            rotated_func = lambda x: func(Q.T @ x)
        case pg.VECTOR:
            rotated_func = lambda x: Q @ func(Q.T @ x)
        case pg.MATRIX:
            rotated_func = lambda x: np.einsum("ij,jkc,lk->ilc", Q, func(Q.T @ x), Q)

    K = np.array([[3.0, 1.0, 0.5], [1.0, 2.0, 0.3], [0.5, 0.3, 1.0]])
    params = {pg.LAME_MU: 0.7, pg.LAME_LAMBDA: 1.3, pg.LAME_MU_COSSERAT: 0.4}

    # The inner products of the interpolant with itself, one row for each grid
    energies = np.empty((2, len(methods)))
    for row, (sd, sd_func, K_sd) in enumerate(
        ((unit_sd, func, K), (rotated_sd, rotated_func, Q @ K @ Q.T))
    ):
        params[pg.SECOND_ORDER_TENSOR] = pg.constant_tensor(sd.num_cells, K_sd)
        data = pp.initialize_data({}, "test", params)
        u_h = discr.interpolate(sd, sd_func)
        for col, method in enumerate(methods):
            energies[row, col] = u_h @ getattr(discr, method)(sd, data) @ u_h

    assert np.allclose(energies[0], energies[1]), (
        f"Energies of {methods}: {energies[0]} on the grid, {energies[1]} rotated"
    )


def check_methods_on_grid(discr: pg.Discretization, sd: pg.Grid) -> None:
    """
    Check that the dofs, the mass and differential matrices, the interpolation and the
    evaluation at the cell centers are defined on the grid, with consistent shapes.
    """
    ndof = discr.ndof(sd)

    mass = discr.assemble_mass_matrix(sd)
    assert mass.shape == (ndof, ndof), f"mass {mass.shape}, ndof {ndof}"

    diff = discr.assemble_diff_matrix(sd)
    assert diff.shape[1] == ndof, f"diff {diff.shape}, ndof {ndof}"

    value_shape = (pg.AMBIENT_DIM,) * discr.tensor_order
    func = lambda x: np.ones(value_shape + (x.shape[1],))
    interp = discr.interpolate(sd, func)
    assert interp.shape == (ndof,), f"interpolant {interp.shape}, ndof {ndof}"

    # VBDM1 does not implement the evaluation at the cell centers, in any dimension
    if not isinstance(discr, pg.VBDM1):
        eval_cc = discr.eval_at_cell_centers(sd)
        assert eval_cc.shape[1] == ndof, f"evaluation {eval_cc.shape}, ndof {ndof}"


def test_methods_on_dims(discr, unit_sd):
    check_methods_on_grid(discr, unit_sd)


def test_methods_on_point_grid(discr_class, ref_sd_0d):
    if 0 not in discr_class.dims:
        pytest.skip(f"{discr_class.__name__} is not defined in 0D")
    check_methods_on_grid(discr_class("test"), ref_sd_0d)
