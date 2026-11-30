"""Module contains tests to validate the voronoi grids."""

import numpy as np
import pytest
import scipy.sparse as sps

import pygeon as pg


def test_simple_voronoi_grid():
    seed = 0
    sd = pg.VoronoiGrid(8, seed=seed)
    sd.compute_geometry()

    # fmt: off
    sd_nodes = np.array([
        [ 0.00000000e+00,  1.11022302e-16,  3.53342180e-01,  1.00000000e+00,
          1.00000000e+00,  1.00000000e+00,  7.67887542e-01,  5.23934774e-01,
          5.70451037e-01,  1.00000000e+00,  6.19064968e-01,  1.00000000e+00,
          6.62130112e-01,  4.95728831e-01,  4.10152948e-01,  0.00000000e+00,
          6.67482256e-01,  0.00000000e+00],
        [ 1.00000000e+00,  9.19679841e-01,  8.07895678e-01,  6.81488414e-01,
          0.00000000e+00,  3.52398389e-01,  6.17573336e-01,  6.71296377e-01,
          8.76019152e-01,  1.00000000e+00,  1.00000000e+00,  7.37627116e-01,
          1.51048971e-01,  2.98912438e-01,  3.18966538e-01,  1.38777878e-17,
          5.55111512e-17,  3.07468908e-01],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,
          0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,
          0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,
          0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  0.00000000e+00,
          0.00000000e+00,  0.00000000e+00],
    ])

    sd_face_nodes_indptr = np.array([
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
        34, 36, 38, 40, 42, 44, 46, 48, 50,
    ])

    sd_face_nodes_indices = np.array([
         0,  1,  4,  5,  3,  5,  9, 10,  8, 10,  8, 11,  9, 11,  1,  2,  0,
        10,  2,  8,  2,  7,  3,  6,  3, 11,  6,  7, 12, 16, 12, 13, 15, 16,
        13, 14, 14, 17, 15, 17,  4, 16,  5, 12,  6, 13,  7, 14,  1, 17,
    ])

    sd_cell_faces_data = np.array([
         1,  1,  1, -1,  1, -1,  1, -1, -1,  1, -1, -1,  1, -1,  1, -1,  1,
        -1, -1,  1, -1, -1, -1, -1,  1,  1, -1,  1, -1, -1,  1,  1,  1,  1,
        -1,  1,  1, -1,  1,
    ])

    sd_cell_faces_indptr = np.array([
         0,  5, 10, 16, 20, 25, 29, 35, 39,
    ])

    sd_cell_faces_indices = np.array([
         0,  4,  7,  8,  9,  2, 11, 15, 21, 22,  5,  9, 10, 11, 12, 13, 13,
        17, 22, 23,  7, 10, 18, 23, 24,  3,  4,  5,  6, 14, 15, 16, 17, 18,
        19,  1, 14, 20, 21,
    ])

    # fmt: on
    sd_face_nodes = sps.csc_array(
        (
            np.ones_like(sd_face_nodes_indices),
            sd_face_nodes_indices,
            sd_face_nodes_indptr,
        )
    )

    sd_cell_faces = sps.csc_array(
        (
            sd_cell_faces_data,
            sd_cell_faces_indices,
            sd_cell_faces_indptr,
        )
    )

    assert np.allclose(sd.nodes, sd_nodes)
    assert np.allclose((sd.face_nodes - sd_face_nodes).data, 0)
    assert np.allclose((sd.cell_faces - sd_cell_faces).data, 0)


def test_out_of_bounds():
    vrt = np.zeros((3, 3))
    vrt[:2] = -1

    with pytest.raises(AssertionError):
        pg.VoronoiGrid(3, vrt)


@pytest.mark.parametrize("dim, h", [(2, 0.05), (3, 0.125)])
def test_dual_voronoi_covers_domain(dim, h):
    # These grids need ghost seeds beyond the opposite nodes of the boundary faces
    sd = pg.unit_grid(dim, h, as_mdg=False)
    sd.compute_geometry()

    dual = pg.DualVoronoiGrid(sd)
    dual.compute_geometry()

    # There is one cell for each internal node of sd
    assert dual.num_cells == np.sum(~sd.tags["domain_boundary_nodes"])

    # The cells fill the unit square or cube exactly, without crossing its boundary
    assert np.isclose(dual.cell_volumes.sum(), 1, rtol=1e-12)
    assert np.all(dual.nodes[:dim] > -1e-12)
    assert np.all(dual.nodes[:dim] < 1 + 1e-12)
