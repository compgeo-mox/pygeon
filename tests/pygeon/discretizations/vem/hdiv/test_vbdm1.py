"""Module contains specific tests for the virtual BDM1 discretization."""

import numpy as np
import porepy as pp
import pytest

import pygeon as pg
from tests.helpers import matrix_equals


@pytest.fixture
def discr():
    return pg.VBDM1("test")


def test_ndof(discr, pentagon_sd):
    assert discr.ndof(pentagon_sd) == 10


def test_mass_matrix(discr, ref_square):
    M = discr.assemble_mass_matrix(ref_square)

    M_known = (
        np.array(
            [
                [13, -1, 0, 3, -1, 7, 3, 0],
                [-1, 13, -3, 0, 7, -1, 0, -3],
                [0, -3, 13, -1, -3, 0, -1, 7],
                [3, 0, -1, 13, 0, 3, 7, -1],
                [-1, 7, -3, 0, 13, -1, 0, -3],
                [7, -1, 0, 3, -1, 13, 3, 0],
                [3, 0, -1, 7, 0, 3, 13, -1],
                [0, -3, 7, -1, -3, 0, -1, 13],
            ]
        )
        / 72
    )

    assert matrix_equals(M.todense(), M_known)


@pytest.mark.parametrize("method", ["assemble_mass_matrix", "assemble_lumped_matrix"])
def test_mass_matrix_on_simplices(discr, unit_sd, method):
    # On segments and triangles the mass matrix and the lumped one are the ones of BDM1,
    # also with a tensor and a weight
    if not discr.defined_on_dim[unit_sd.dim]:
        pytest.skip(f"VBDM1 is not defined in {unit_sd.dim}D")

    K = np.array([[3.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    params = {
        pg.SECOND_ORDER_TENSOR: pg.constant_tensor(unit_sd.num_cells, K),
        pg.WEIGHT: 1 + unit_sd.cell_centers[0],
    }
    data = pp.initialize_data({}, "test", params)

    M = getattr(discr, method)(unit_sd, data)
    M_known = getattr(pg.BDM1("test"), method)(unit_sd, data)
    assert matrix_equals(M.todense(), M_known.todense())


def test_mass_matrix_on_concave_cell(discr, concave_quad):
    # The mass matrix is exact for the linear vector fields
    func = lambda x: np.array([1 + x[0] - 2 * x[1], 3 * x[0] + x[1], 0 * x[0]])
    q = discr.interpolate(concave_quad, func)
    energy = q @ discr.assemble_mass_matrix(concave_quad) @ q

    # The cell consists of two triangles of area 1 / 8, on which the quadrature rule at
    # the midpoints of the edges is exact
    midpoints = np.array(
        [
            [0.25, 0.5, 0.25, 0.75, 0.75, 0.5],
            [0.25, 0.75, 0.5, 0.25, 0.5, 0.75],
            [0, 0, 0, 0, 0, 0],
        ]
    )
    energy_known = np.sum(func(midpoints) ** 2) / 24

    assert np.isclose(energy, energy_known), f"{energy} instead of {energy_known}"


def test_eval_at_cell_nodes(discr, unit_poly_sd):
    # The values of a linear vector field, for each component and cell-node pair
    func = lambda x: np.array([1 + x[0] - 2 * x[1], 3 * x[0] + x[1], 0 * x[0]])
    vals = discr.eval_at_cell_nodes(unit_poly_sd) @ discr.interpolate(
        unit_poly_sd, func
    )
    nodes, _, _ = discr.get_faces_of_cell_nodes(unit_poly_sd)

    assert np.allclose(vals, func(unit_poly_sd.nodes[:, nodes])[:2].ravel())


def test_eval_at_cell_nodes_3d(discr, unit_sd_3d):
    # The evaluation at the nodes is also available on tetrahedra
    func = lambda x: np.array([1 + x[0] - 2 * x[1], 3 * x[2] + x[1], x[0] - x[2]])
    vals = discr.eval_at_cell_nodes(unit_sd_3d) @ discr.interpolate(unit_sd_3d, func)
    nodes, _, _ = discr.get_faces_of_cell_nodes(unit_sd_3d)

    assert np.allclose(vals, func(unit_sd_3d.nodes[:, nodes]).ravel())


def test_assemble_gradient_moments(discr, unit_poly_sd):
    # For a constant vector field, only the products with the gradients of the linear
    # monomials are nonzero, since these have zero mean. Their gradients are the inverse
    # of the diameter
    sd = unit_poly_sd
    num_pairs = discr.get_faces_of_cell_nodes(sd)[0].size
    q_at_nodes = np.repeat([2, -3], num_pairs)

    moments = discr.assemble_gradient_moments(sd) @ q_at_nodes
    known = np.kron([2, -3, 0, 0, 0], sd.cell_volumes / sd.cell_diameters())
    assert np.allclose(moments, known), f"Moments {moments} != {known}"


def test_proj_to_PwPolynomials(discr, unit_poly_sd):
    # The projection preserves the linear vector fields, including the rotations
    func = lambda x: np.array([1 + x[0] - 2 * x[1], 3 * x[0] + x[1], 0 * x[0]])
    proj = discr.proj_to_PwPolynomials(unit_poly_sd)
    vals = proj @ discr.interpolate(unit_poly_sd, func)
    known = pg.VecPwMLinears("test").interpolate(unit_poly_sd, func)
    assert np.allclose(vals, known), f"Projection {vals} != {known}"


def test_error_in_3d(discr, unit_sd_3d):
    with pytest.raises(NotImplementedError):
        discr.assemble_mass_matrix(unit_sd_3d)
    with pytest.raises(NotImplementedError):
        discr.assemble_lumped_matrix(unit_sd_3d)


def test_proj_to_RT0(discr, ref_square):
    P = discr.proj_to_RT0(ref_square)

    P_known = (
        np.array(
            [
                [1, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 1, 0],
                [0, 0, 0, 1, 0, 0, 0, 1],
            ]
        )
        / 2
    )

    assert matrix_equals(P.todense(), P_known)


def test_proj_from_RT0(discr, unit_poly_sd):
    # The constant vector fields are in both spaces
    func = lambda _: np.array([1, 2, 0])
    interp_vrt0 = pg.VRT0("test").interpolate(unit_poly_sd, func)
    interp = discr.proj_from_RT0(unit_poly_sd) @ interp_vrt0

    assert np.allclose(interp, discr.interpolate(unit_poly_sd, func))


def test_diff_matrix(discr, ref_square):
    D = discr.assemble_diff_matrix(ref_square)

    D_known = np.array([[-1, 1, -1, 1, -1, 1, -1, 1]]) / 2
    assert matrix_equals(D.todense(), D_known)


def test_interpolate_and_eval(discr, unit_poly_sd):
    # The linear vector fields are in the space, also on polygonal cells
    func = lambda x: np.array([1 + x[0] - 2 * x[1], 3 * x[0] + x[1], 0 * x[0]])
    eval_h = discr.eval_at_cell_centers(unit_poly_sd) @ discr.interpolate(
        unit_poly_sd, func
    )

    assert np.allclose(eval_h, func(unit_poly_sd.cell_centers).ravel())


def test_interpolate(discr, ref_square):
    fun = lambda x: np.array([x[0], 0 * x[0], 0 * x[0]])

    vals = discr.interpolate(ref_square, fun)
    vals_known = np.array([0, 1, 0, 0, 0, 1, 0, 0])

    assert np.allclose(vals, vals_known)

    # projecting the interpolant gives the interpolant of the lowest order space
    proj = discr.proj_to_RT0(ref_square) @ vals
    assert np.allclose(proj, pg.RT0("test").interpolate(ref_square, fun))


def test_lumped_matrix(discr, ref_square):
    L = discr.assemble_lumped_matrix(ref_square)

    # At the node (0, 0), the vectors x_{f, v} - x_K are (-1, -3) / 6 on the bottom face
    # and (-3, -1) / 6 on the left one, which gives 3 / 12 on the diagonal and 1 / 12
    # between the two outward fluxes. The other nodes are the same by symmetry, and the
    # normals of the left and bottom faces point inward
    L_known = (
        np.array(
            [
                [3, 0, 0, 0, 0, 0, 1, 0],
                [0, 3, -1, 0, 0, 0, 0, 0],
                [0, -1, 3, 0, 0, 0, 0, 0],
                [0, 0, 0, 3, 0, 1, 0, 0],
                [0, 0, 0, 0, 3, 0, 0, -1],
                [0, 0, 0, 1, 0, 3, 0, 0],
                [1, 0, 0, 0, 0, 0, 3, 0],
                [0, 0, 0, 0, -1, 0, 0, 3],
            ]
        )
        / 12
    )

    assert matrix_equals(L.todense(), L_known)


def test_lumped_matrix_with_small_weight(discr, unit_poly_sd):
    # The entries of the cells with a very small weight are not removed
    weight = np.full(unit_poly_sd.num_cells, 1e-14)
    weight[0] = 1
    data = pp.initialize_data({}, "test", {pg.WEIGHT: weight})

    diagonal = discr.assemble_lumped_matrix(unit_poly_sd, data).diagonal()
    assert np.all(diagonal > 0), f"Diagonal {diagonal}"


def test_assemble_nat_bc(discr, pentagon_sd):
    fun = lambda x: x[0] + x[1]
    faces = pentagon_sd.tags["domain_boundary_faces"]

    vals = discr.assemble_nat_bc(pentagon_sd, fun, faces.nonzero()[0])
    vals_from_bool = discr.assemble_nat_bc(pentagon_sd, fun, faces)

    vals_known = np.array([6, 22, 31, 30, 16, 12, 26, 32, 27, 8]) / 12

    assert np.allclose(vals, vals_known)
    assert np.allclose(vals_from_bool, vals_known)
