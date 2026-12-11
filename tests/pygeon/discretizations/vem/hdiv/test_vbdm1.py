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
                [28, -16, 0, 3, -16, 22, 3, 0],
                [-16, 28, -3, 0, 22, -16, 0, -3],
                [0, -3, 28, -16, -3, 0, -16, 22],
                [3, 0, -16, 28, 0, 3, 22, -16],
                [-16, 22, -3, 0, 28, -16, 0, -3],
                [22, -16, 0, 3, -16, 28, 3, 0],
                [3, 0, -16, 22, 0, 3, 28, -16],
                [0, -3, 22, -16, -3, 0, -16, 28],
            ]
        )
        / 72
    )

    assert matrix_equals(M.todense(), M_known)


def test_mass_matrix_on_simplices(discr, unit_sd_2d):
    # On triangles the mass matrix is the one of BDM1, also with a tensor and a weight
    K = np.array([[3.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    params = {
        pg.SECOND_ORDER_TENSOR: pg.constant_tensor(unit_sd_2d.num_cells, K),
        pg.WEIGHT: 1 + unit_sd_2d.cell_centers[0],
    }
    data = pp.initialize_data({}, "test", params)

    M = discr.assemble_mass_matrix(unit_sd_2d, data)
    M_known = pg.BDM1("test").assemble_mass_matrix(unit_sd_2d, data)
    assert matrix_equals(M.todense(), M_known.todense())


def test_error_in_3d(discr, unit_sd_3d):
    with pytest.raises(NotImplementedError, match="only implemented in 2D, not 3D"):
        discr.assemble_mass_matrix(unit_sd_3d)


def test_proj_to_VRT0(discr, ref_square):
    P = discr.proj_to_VRT0(ref_square)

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


def test_proj_from_RT0(discr, ref_square):
    with pytest.raises(NotImplementedError):
        discr.proj_from_RT0(ref_square)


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
    proj = discr.proj_to_VRT0(ref_square) @ vals
    assert np.allclose(proj, pg.RT0("test").interpolate(ref_square, fun))


def test_lumped(discr, ref_square):
    with pytest.raises(NotImplementedError):
        discr.assemble_lumped_matrix(ref_square)


def test_assemble_nat_bc(discr, pentagon_sd):
    fun = lambda x: x[0] + x[1]
    faces = pentagon_sd.tags["domain_boundary_faces"]

    vals = discr.assemble_nat_bc(pentagon_sd, fun, faces.nonzero()[0])
    vals_from_bool = discr.assemble_nat_bc(pentagon_sd, fun, faces)

    vals_known = np.array([6, 22, 31, 30, 16, 12, 26, 32, 27, 8]) / 12

    assert np.allclose(vals, vals_known)
    assert np.allclose(vals_from_bool, vals_known)
