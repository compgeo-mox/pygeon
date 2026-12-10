"""Module contains specific tests for the P2 discretization."""

import numpy as np
import pytest

import pygeon as pg
from tests.helpers import matrix_equals


@pytest.fixture
def discr() -> pg.PwQuadratics:
    return pg.PwQuadratics("test")


def test_ndof(discr, unit_sd):
    factor = [0, 3, 6, 10]
    assert discr.ndof(unit_sd) == unit_sd.num_cells * factor[unit_sd.dim]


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
                        [6, -1, -1, 0, 0, -4],
                        [-1, 6, -1, 0, -4, 0],
                        [-1, -1, 6, -4, 0, 0],
                        [0, 0, -4, 32, 16, 16],
                        [0, -4, 0, 16, 32, 16],
                        [-4, 0, 0, 16, 16, 32],
                    ]
                )
                / 360
            )
        case 3:
            M_known = (
                np.array(
                    [
                        [3.0, 0.5, 0.5, 0.5, -2.0, -2.0, -2.0, -3.0, -3.0, -3.0],
                        [0.5, 3.0, 0.5, 0.5, -2.0, -3.0, -3.0, -2.0, -2.0, -3.0],
                        [0.5, 0.5, 3.0, 0.5, -3.0, -2.0, -3.0, -2.0, -3.0, -2.0],
                        [0.5, 0.5, 0.5, 3.0, -3.0, -3.0, -2.0, -3.0, -2.0, -2.0],
                        [-2.0, -2.0, -3.0, -3.0, 16.0, 8.0, 8.0, 8.0, 8.0, 4.0],
                        [-2.0, -3.0, -2.0, -3.0, 8.0, 16.0, 8.0, 8.0, 4.0, 8.0],
                        [-2.0, -3.0, -3.0, -2.0, 8.0, 8.0, 16.0, 4.0, 8.0, 8.0],
                        [-3.0, -2.0, -2.0, -3.0, 8.0, 8.0, 4.0, 16.0, 8.0, 8.0],
                        [-3.0, -2.0, -3.0, -2.0, 8.0, 4.0, 8.0, 8.0, 16.0, 8.0],
                        [-3.0, -3.0, -2.0, -2.0, 4.0, 8.0, 8.0, 8.0, 8.0, 16.0],
                    ]
                )
                / 1260
            )

    assert matrix_equals(M.todense(), M_known)

    # The zero entries are not stored, e.g. the round-off of the change of basis
    num_nonzeros = np.count_nonzero(M_known)
    assert M.nnz == num_nonzeros, f"{M.nnz} stored entries, {num_nonzeros} nonzero"


def test_get_vertex_dof_lookup_array(discr, ref_sd):
    # On a single cell, the vertex i has the dof i, followed by the dofs of the edges
    vertex_dofs = discr.get_vertex_dof_lookup_array(ref_sd).toarray().ravel()
    assert np.array_equal(vertex_dofs, np.arange(ref_sd.dim + 1)), vertex_dofs


def test_source(discr, unit_sd_2d):
    func = lambda _: 2
    source = discr.source_term(unit_sd_2d, func)

    assert np.isclose(source.sum(), 2)


def test_broken_grad(discr, unit_sd):
    func = lambda x: x[0] + 2 * x[1] + 3 * x[2]
    grad_func = lambda _: np.arange(1, 4)

    interp = discr.interpolate(unit_sd, func)
    grad_interp = pg.VecPwLinears().interpolate(unit_sd, grad_func)

    grad = discr.assemble_broken_grad_matrix(unit_sd)

    assert np.allclose(grad @ interp, grad_interp)

    # No round-off entries are stored where the gradients cancel
    smallest, largest = np.abs(grad.data).min(), np.abs(grad.data).max()
    assert smallest > 1e-10 * largest, f"stored entries from {smallest} to {largest}"
