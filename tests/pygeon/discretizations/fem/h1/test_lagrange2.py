"""Module contains specific tests for the Lagrangean L2 discretization."""

import numpy as np
import pytest

import pygeon as pg
from tests.helpers import matrix_equals


@pytest.fixture
def discr() -> pg.Lagrange2:
    return pg.Lagrange2("test")


def test_ndof(discr, unit_sd):
    match unit_sd.dim:
        case 1:
            num_edges = unit_sd.num_cells
        case 2:
            num_edges = unit_sd.num_faces
        case 3:
            num_edges = unit_sd.num_ridges

    assert discr.ndof(unit_sd) == unit_sd.num_nodes + num_edges


def test_assemble_mass_matrix(discr, ref_sd):
    M = discr.assemble_mass_matrix(ref_sd)

    match ref_sd.dim:
        case 1:
            M_known = (
                np.array(
                    [
                        [4, -1, 2],
                        [-1, 4, 2],
                        [2, 2, 16],
                    ]
                )
                / 30
            )
        case 2:
            M_known = (
                np.array(
                    [
                        [6, -1, -1, -4, 0, 0],
                        [-1, 6, -1, 0, -4, 0],
                        [-1, -1, 6, 0, 0, -4],
                        [-4, 0, 0, 32, 16, 16],
                        [0, -4, 0, 16, 32, 16],
                        [0, 0, -4, 16, 16, 32],
                    ]
                )
                / 360
            )
        case 3:
            M_known = (
                np.array(
                    [
                        [6, 1, 1, 1, -4, -4, -4, -6, -6, -6],
                        [1, 6, 1, 1, -4, -6, -6, -4, -4, -6],
                        [1, 1, 6, 1, -6, -4, -6, -4, -6, -4],
                        [1, 1, 1, 6, -6, -6, -4, -6, -4, -4],
                        [-4, -4, -6, -6, 32, 16, 16, 16, 16, 8],
                        [-4, -6, -4, -6, 16, 32, 16, 16, 8, 16],
                        [-4, -6, -6, -4, 16, 16, 32, 8, 16, 16],
                        [-6, -4, -4, -6, 16, 16, 8, 32, 16, 16],
                        [-6, -4, -6, -4, 16, 8, 16, 16, 32, 16],
                        [-6, -6, -4, -4, 8, 16, 16, 16, 16, 32],
                    ]
                )
                / 2520
            )

    assert matrix_equals(M.todense(), M_known)


def test_assemble_diff_matrix(discr, ref_sd):
    D = discr.assemble_diff_matrix(ref_sd)

    match ref_sd.dim:
        case 1:
            D_known = np.array(
                [
                    [-3.0, -1.0, 4.0],
                    [1.0, 3.0, -4.0],
                ]
            )
        case 2:
            D_known = np.array(
                [
                    [0.0, -3.0, -1.0, 4.0, 0.0, 0.0],
                    [-3.0, 0.0, -1.0, 0.0, 4.0, 0.0],
                    [-3.0, -1.0, 0.0, 0.0, 0.0, 4.0],
                    [0.0, 1.0, 3.0, -4.0, 0.0, 0.0],
                    [1.0, 0.0, 3.0, 0.0, -4.0, 0.0],
                    [1.0, 3.0, 0.0, 0.0, 0.0, -4.0],
                ]
            )
        case 3:
            D_known = np.array(
                [
                    [-3.0, -1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [-3.0, 0.0, -1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
                    [-3.0, 0.0, 0.0, -1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0],
                    [0.0, -3.0, -1.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0],
                    [0.0, -3.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0],
                    [0.0, 0.0, -3.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0],
                    [1.0, 3.0, 0.0, 0.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 3.0, 0.0, 0.0, -4.0, 0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 3.0, 0.0, 0.0, -4.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0, -4.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, -4.0, 0.0],
                    [0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.0],
                ]
            )

    assert matrix_equals(D.todense(), D_known)


def test_assemble_stiff_matrix(discr, ref_sd):
    M = discr.assemble_stiff_matrix(ref_sd)

    match ref_sd.dim:
        case 1:
            M_known = (
                np.array(
                    [
                        [14.0, 2.0, -16.0],
                        [2.0, 14.0, -16.0],
                        [-16.0, -16.0, 32.0],
                    ]
                )
                / 6
            )
        case 2:
            M_known = (
                np.array(
                    [
                        [6.0, 1.0, 1.0, 0.0, -4.0, -4.0],
                        [1.0, 3.0, 0.0, 0.0, 0.0, -4.0],
                        [1.0, 0.0, 3.0, 0.0, -4.0, 0.0],
                        [0.0, 0.0, 0.0, 16.0, -8.0, -8.0],
                        [-4.0, 0.0, -4.0, -8.0, 16.0, 0.0],
                        [-4.0, -4.0, 0.0, -8.0, 0.0, 16.0],
                    ]
                )
                / 6
            )
        case 3:
            M_known = (
                np.array(
                    [
                        [9.0, 1.0, 1.0, 1.0, -6.0, -6.0, -6.0, 2.0, 2.0, 2.0],
                        [1.0, 3.0, 0.0, 0.0, -4.0, 1.0, 1.0, -1.0, -1.0, 0.0],
                        [1.0, 0.0, 3.0, 0.0, 1.0, -4.0, 1.0, -1.0, 0.0, -1.0],
                        [1.0, 0.0, 0.0, 3.0, 1.0, 1.0, -4.0, 0.0, -1.0, -1.0],
                        [-6.0, -4.0, 1.0, 1.0, 24.0, 4.0, 4.0, -8.0, -8.0, -8.0],
                        [-6.0, 1.0, -4.0, 1.0, 4.0, 24.0, 4.0, -8.0, -8.0, -8.0],
                        [-6.0, 1.0, 1.0, -4.0, 4.0, 4.0, 24.0, -8.0, -8.0, -8.0],
                        [2.0, -1.0, -1.0, 0.0, -8.0, -8.0, -8.0, 16.0, 4.0, 4.0],
                        [2.0, -1.0, 0.0, -1.0, -8.0, -8.0, -8.0, 4.0, 16.0, 4.0],
                        [2.0, 0.0, -1.0, -1.0, -8.0, -8.0, -8.0, 4.0, 4.0, 16.0],
                    ]
                )
                / 30
            )

    assert matrix_equals(M.todense(), M_known)


def test_range_discr(discr):
    with pytest.raises(NotImplementedError):
        discr.get_range_discr_class(0)

    assert discr.get_range_discr_class(1) is pg.PwLinears
    assert discr.get_range_discr_class(2) is pg.BDM1
    assert discr.get_range_discr_class(3) is pg.NedelecF1


def test_assemble_nat_bc(discr, unit_sd):
    # Quadratic data and test function are represented exactly, so the product is
    # the exact integral over the face x = 0, a point in 1d
    g = lambda x: 1 + x[1] ** 2 + x[1] * x[2]
    w = lambda x: 2 + x[2] ** 2 + x[1]
    exact = {1: 2, 2: 41 / 12, 3: 335 / 72}[unit_sd.dim]

    b_faces = np.isclose(unit_sd.face_centers[0], 0)
    b = discr.assemble_nat_bc(unit_sd, g, b_faces)

    assert np.isclose(b @ discr.interpolate(unit_sd, w), exact)


def test_assemble_nat_bc_no_faces(discr, unit_sd):
    b_faces = np.zeros(unit_sd.num_faces, dtype=bool)
    b = discr.assemble_nat_bc(unit_sd, lambda x: x[0], b_faces)

    assert b.shape == (discr.ndof(unit_sd),)
    assert not np.any(b)


def test_proj_to_PwPolynomials_on_fracture_grids(discr, mdg):
    # The faces of the 2D grids of a mixed-dimensional grid are not numbered as the
    # local edges of the cells, so that the projection must order them
    func = lambda x: (1 + x[0] + 2 * x[1] + 3 * x[2]) ** 2
    p2 = pg.PwQuadratics()
    for sd in mdg.subdomains():
        if sd.dim == 0:
            continue
        proj = discr.proj_to_PwPolynomials(sd)
        diff = proj @ discr.interpolate(sd, func) - p2.interpolate(sd, func)
        assert np.allclose(diff, 0), (
            f"Projection error {abs(diff).max()} on dim {sd.dim}"
        )
