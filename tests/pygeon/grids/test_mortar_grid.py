"""Module contains tests for the mortar grids."""

import numpy as np
import scipy.sparse as sps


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


def test_signed_mortar_to_primary(mdg):
    for mg in mdg.interfaces():
        sd_up = mg.sd_pair[0]
        faces, mortar_cells, signs = sps.find(mg.signed_mortar_to_primary)

        # Each mortar cell is mapped to the face of the primary grid that it lies on
        np.testing.assert_array_equal(np.sort(mortar_cells), np.arange(mg.num_cells))
        np.testing.assert_allclose(
            sd_up.face_centers[:, faces], mg.cell_centers[:, mortar_cells], atol=1e-12
        )

        # The normals multiplied by the signs point out of the primary grid, i.e. in
        # the direction from the center of the only adjacent cell to the face
        cells_up = abs(sd_up.cell_faces).tocsr()[faces].indices
        outward = sd_up.face_centers[:, faces] - sd_up.cell_centers[:, cells_up]
        products = np.sum(signs * sd_up.face_normals[:, faces] * outward, axis=0)

        np.testing.assert_allclose(np.abs(signs), 1)
        assert np.all(products > 0), f"Inward normals on an interface: {products}"


def test_cell_faces(mdg):
    for mg in mdg.interfaces():
        sd_up, sd_down = mg.sd_pair
        faces, cells_down, signs = sps.find(mg.cell_faces)

        # Each cell of the secondary grid is connected to the faces of the primary grid
        # that lie on it, one per side of the interface
        num_faces = np.bincount(cells_down, minlength=sd_down.num_cells)
        assert np.all(num_faces == mg.num_sides()), (
            f"{num_faces} faces per cell, on an interface with {mg.num_sides()} sides"
        )
        np.testing.assert_allclose(
            sd_up.face_centers[:, faces],
            sd_down.cell_centers[:, cells_down],
            atol=1e-12,
        )

        # The signs are opposite to the ones of the outward normals, which are the
        # entries of cell_faces of the primary grid
        outward_signs = sd_up.cell_faces.sum(axis=1)[faces]
        np.testing.assert_allclose(signs, -outward_signs)
