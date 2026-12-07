"""Module contains tests for the restriction operators."""

import numpy as np
import scipy.sparse as sps

import pygeon as pg
from pygeon.numerics.restrictions import create_restriction, zero_tip_dofs


def test_remove_tip_faces(mdg_embedded_frac_2d):
    mdg = mdg_embedded_frac_2d
    P = pg.remove_tip_dofs(mdg, 1)

    assert np.allclose(P.data, 1)
    num_faces = P.shape[1]
    assert P.shape[0] == num_faces - 2


def test_remove_tip_cells(mdg_embedded_frac_2d):
    P = pg.remove_tip_dofs(mdg_embedded_frac_2d, 0)
    P_known = sps.eye_array(*P.shape)

    assert np.allclose((P - P_known).data, 0)


def test_zero_tip_faces(mdg_embedded_frac_2d):
    # The tip faces are the end points of the fracture, at y = 0.25 and y = 0.75
    keep_faces = []
    for sd in mdg_embedded_frac_2d.subdomains():
        y = sd.face_centers[1]
        is_tip = (sd.dim == 1) & (np.isclose(y, 0.25) | np.isclose(y, 0.75))
        keep_faces.append(~is_tip)
    known = np.diag(np.concatenate(keep_faces))

    P = zero_tip_dofs(mdg_embedded_frac_2d, 1)

    assert np.sum(known) == P.shape[0] - 2
    np.testing.assert_array_equal(P.toarray(), known)


def test_create_restriction():
    R = create_restriction(np.array([True, False, False, True]))

    np.testing.assert_array_equal(R.toarray(), [[1, 0, 0, 0], [0, 0, 0, 1]])


def test_restrict_csc_array():
    A = np.arange(1, 13).reshape((3, 4))
    rows = np.array([True, False, True])
    cols = np.array([False, True, True, False])

    A_sub = pg.restrict_csc_array(sps.csc_array(A), rows, cols)

    np.testing.assert_array_equal(A_sub.toarray(), [[2, 3], [10, 11]])
