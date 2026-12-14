"""Module contains specific tests for the Lagrangean L1 discretization."""

import numpy as np
import porepy as pp
import pytest

import pygeon as pg
from tests.helpers import matrix_equals


@pytest.fixture
def discr() -> pg.Lagrange1:
    return pg.Lagrange1("test")


@pytest.fixture
def vector_field() -> np.ndarray:
    return np.array([[1], [1], [1]])


def test_ndof(discr: pg.Lagrange1, unit_sd: pg.Grid):
    assert discr.ndof(unit_sd) == unit_sd.num_nodes


def test_assemble_mass_matrix(discr: pg.Lagrange1, ref_sd: pg.Grid):
    M = discr.assemble_mass_matrix(ref_sd)

    match ref_sd.dim:
        case 1:
            M_known = (
                np.array(
                    [
                        [2, 1],
                        [1, 2],
                    ]
                )
                / 6
            )
        case 2:
            M_known = (
                np.array(
                    [
                        [2, 1, 1],
                        [1, 2, 1],
                        [1, 1, 2],
                    ]
                )
                / 24
            )
        case 3:
            M_known = (
                np.array(
                    [
                        [2, 1, 1, 1],
                        [1, 2, 1, 1],
                        [1, 1, 2, 1],
                        [1, 1, 1, 2],
                    ]
                )
                / 120
            )

    assert matrix_equals(M.todense(), M_known)


def test_assemble_diff_matrix(discr: pg.Lagrange1, ref_sd: pg.Grid):
    M = discr.assemble_diff_matrix(ref_sd)

    match ref_sd.dim:
        case 1:
            M_known = np.array(
                [
                    [-1, 1],
                ]
            )
        case 2:
            M_known = np.array(
                [
                    [0, -1, 1],
                    [-1, 0, 1],
                    [-1, 1, 0],
                ]
            )
        case 3:
            M_known = np.array(
                [
                    [-1, 1, 0, 0],
                    [-1, 0, 1, 0],
                    [-1, 0, 0, 1],
                    [0, -1, 1, 0],
                    [0, -1, 0, 1],
                    [0, 0, -1, 1],
                ]
            )

    assert matrix_equals(M.todense(), M_known)


def test_assemble_stiff_matrix(discr: pg.Lagrange1, ref_sd: pg.Grid):
    M = discr.assemble_stiff_matrix(ref_sd)

    match ref_sd.dim:
        case 1:
            M_known = np.array(
                [
                    [1, -1],
                    [-1, 1],
                ]
            )
        case 2:
            M_known = (
                np.array(
                    [
                        [2, -1, -1],
                        [-1, 1, 0],
                        [-1, 0, 1],
                    ]
                )
                / 2
            )
        case 3:
            M_known = (
                np.array(
                    [
                        [3, -1, -1, -1],
                        [-1, 1, 0, 0],
                        [-1, 0, 1, 0],
                        [-1, 0, 0, 1],
                    ]
                )
                / 6
            )

    assert matrix_equals(M.todense(), M_known)


def test_assemble_adv_matrix(
    discr: pg.Lagrange1, ref_sd: pg.Grid, vector_field: np.ndarray
):
    data = pp.initialize_data({}, "test", {pg.VECTOR_FIELD: vector_field})
    M = discr.assemble_adv_matrix(ref_sd, data=data)

    match ref_sd.dim:
        case 1:
            M_known = (
                np.array(
                    [
                        [-1, 1],
                        [-1, 1],
                    ]
                )
                / 2
            )
        case 2:
            M_known = (
                np.array(
                    [
                        [-2, 1, 1],
                        [-2, 1, 1],
                        [-2, 1, 1],
                    ]
                )
                / 6
            )
        case 3:
            M_known = (
                np.array(
                    [
                        [-3, 1, 1, 1],
                        [-3, 1, 1, 1],
                        [-3, 1, 1, 1],
                        [-3, 1, 1, 1],
                    ]
                )
                / 24
            )

    assert matrix_equals(M.todense(), M_known)


def test_assemble_adv_matrix_default(discr: pg.Lagrange1, ref_sd: pg.Grid):
    M = discr.assemble_adv_matrix(ref_sd)

    assert np.allclose(M.todense(), 0)


def test_eval_at_cell_centers_on_point_grid(discr, ref_sd_0d):
    # The cell of the point grid has no nodes: errstate turns a division by their
    # number into an error
    with np.errstate(divide="raise"):
        P = discr.eval_at_cell_centers(ref_sd_0d)
    assert P.shape == (1, 0), f"Shape {P.shape} instead of (1, 0)"


def test_range_discr(discr: pg.Lagrange1):
    with pytest.raises(NotImplementedError):
        discr.get_range_discr_class(0)

    assert discr.get_range_discr_class(1) is pg.PwConstants
    assert discr.get_range_discr_class(2) is pg.RT0
    assert discr.get_range_discr_class(3) is pg.NedelecR0


def test_assemble_lumped_matrix(discr: pg.Lagrange1, ref_sd: pg.Grid):
    from math import factorial

    L = discr.assemble_lumped_matrix(ref_sd)
    L_known = np.eye(ref_sd.dim + 1) / factorial(ref_sd.dim + 1)

    assert matrix_equals(L.todense(), L_known)
