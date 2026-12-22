"""Module contains specific tests for the symmetric matrix P0 discretization."""

import numpy as np
import pytest

import pygeon as pg


@pytest.fixture
def discr() -> pg.SymMatPwConstants:
    return pg.SymMatPwConstants("test")


def test_proj_to_PwPolynomials(discr, ref_sd):
    # The dofs are the upper triangular entries, row by row. In each row of the matrix,
    # the one is in the column of the dof of that entry
    match ref_sd.dim:
        case 1:
            dof_of_entry = [0]
        case 2:
            dof_of_entry = [0, 1, 1, 2]
        case 3:
            dof_of_entry = [0, 1, 2, 1, 3, 4, 2, 4, 5]
    known = np.eye(discr.ndof(ref_sd))[dof_of_entry]

    proj = discr.proj_to_PwPolynomials(ref_sd)

    np.testing.assert_array_equal(proj.toarray(), known)


def test_assemble_symmetrizing_matrix_2d(discr, ref_square):
    known = np.array([[1, 0, 0, 0], [0, 0.5, 0.5, 0], [0, 0, 0, 1]])
    sym = discr.assemble_symmetrizing_matrix(ref_square)

    np.testing.assert_allclose(sym.toarray(), known)


def test_mat_invert(discr, unit_sd):
    # On a grid of dimension dim, only the leading block of size dim is inverted
    dim = unit_sd.dim
    A = np.array([[1, 2, 3], [2, 5, 6], [3, 6, 10]])
    A_inv = np.zeros((pg.AMBIENT_DIM, pg.AMBIENT_DIM))
    A_inv[:dim, :dim] = np.linalg.inv(A[:dim, :dim])

    inverse = discr.mat_invert(unit_sd, discr.interpolate(unit_sd, lambda _: A))
    known = discr.interpolate(unit_sd, lambda _: A_inv)

    np.testing.assert_allclose(inverse, known, atol=1e-12)
