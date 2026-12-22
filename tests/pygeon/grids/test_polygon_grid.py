"""Tests for the grids of polygons."""

import numpy as np
import pytest

import pygeon as pg


def test_two_triangles():
    # The unit square split along the diagonal from node 0 to node 2
    nodes = np.array([[0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0], np.zeros(4)])
    cell_nodes = np.array([[0, 0], [1, 2], [2, 3]])

    sd = pg.PolygonGrid(nodes, [cell_nodes])

    # Faces in lexicographic order: (0, 1), (0, 2), (0, 3), (1, 2), (2, 3)
    fn_known = np.array([[0, 0, 0, 1, 2], [1, 2, 3, 2, 3]])
    assert np.array_equal(sd.face_nodes.indices.reshape(-1, 2).T, fn_known)

    # The diagonal (0, 2) has opposite orientations in the two cells
    cf_known = np.array([[1, 0], [-1, 1], [0, -1], [1, 0], [0, 1]])
    assert np.array_equal(sd.cell_faces.toarray(), cf_known)

    sd.compute_geometry()
    assert np.allclose(sd.cell_volumes, 0.5)


def test_unused_nodes():
    # The two triangles of test_two_triangles, plus a last node that is in no cell
    nodes = np.array(
        [[0.0, 1.0, 1.0, 0.0, 2.0], [0.0, 0.0, 1.0, 1.0, 2.0], np.zeros(5)]
    )
    cell_nodes = np.array([[0, 0], [1, 2], [2, 3]])

    with pytest.raises(ValueError):
        pg.PolygonGrid(nodes, [cell_nodes])


def test_mixed_cells():
    # A unit square next to a triangle, sharing the face (1, 4)
    nodes = np.array(
        [[0.0, 1.0, 2.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0, 1.0], np.zeros(5)]
    )
    square = np.array([[0], [1], [4], [3]])
    triangle = np.array([[1], [2], [4]])

    sd = pg.PolygonGrid(nodes, [square, triangle])

    assert sd.cell_faces.shape == (6, 2)
    assert np.array_equal(sd.cell_faces.indptr, [0, 4, 7])

    # Only the shared face belongs to both cells, with opposite orientations
    shared = np.flatnonzero(np.abs(sd.cell_faces).sum(axis=1) == 2)
    assert shared.size == 1
    assert sd.cell_faces[shared].sum() == 0

    sd.compute_geometry()
    assert np.allclose(sd.cell_volumes, [1.0, 0.5])
