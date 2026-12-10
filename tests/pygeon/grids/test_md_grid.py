"""Module contains tests to validate geometrical computations of mixed-dimensional
grid."""

import numpy as np
import scipy.sparse as sps

import pygeon as pg


def test_faces_and_ridges(mdg_embedded_frac_2d):
    # Hardcoded tests that indicate changes in gmsh or porepy meshing
    assert mdg_embedded_frac_2d.num_subdomain_faces() == 39
    assert mdg_embedded_frac_2d.num_subdomain_ridges() == 16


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


def test_mdg_2d(mdg_embedded_frac_2d):
    def known_face_ridges():
        data = np.array([1, -1])
        indices = np.array([10, 11])
        indptr = np.array([0, 0, 0, 2])

        return sps.csc_array((data, indices, indptr), (16, 3))

    mg = mdg_embedded_frac_2d.interfaces()[0]

    assert mg.ridge_peaks.shape == (0, 0)
    assert (mg.face_ridges - known_face_ridges()).nnz == 0


def test_mdg_3d(mdg):
    for mg in mdg.interfaces():
        sd_down = mg.sd_pair[1]

        # Check that the lower-dimensional faces occur twice, except at tips.
        if mg.dim >= 1:
            sums = np.sum(np.abs(mg.face_ridges), axis=0)
            assert np.allclose(sums[sd_down.tags["tip_faces"]], 0)
            assert np.allclose(sums[~sd_down.tags["tip_faces"]], 2)

        # Check that the lower-dimensional ridges occur twice, except at tips.
        if mg.dim >= 2:
            sums = np.sum(np.abs(mg.ridge_peaks), axis=0)
            assert np.allclose(sums[sd_down.tags["tip_nodes"]], 0)
            assert np.allclose(sums[~sd_down.tags["tip_nodes"]], 2)


def test_mdg_3d_itsc(_mdg_dict):
    mdg = _mdg_dict["fracs_3D"]

    for mg in mdg.interfaces(dim=1):
        assert mg.ridge_peaks.shape == (0, 0)
        assert mg.face_ridges.shape == (20, 2)

    for mg in mdg.interfaces(dim=2):
        assert mg.ridge_peaks.shape == (112, 20)
        assert mg.face_ridges.shape == (392, 32)
