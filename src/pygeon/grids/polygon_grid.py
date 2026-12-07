"""Module for 2D grids of polygons."""

import numpy as np
import scipy.sparse as sps

import pygeon as pg


class PolygonGrid(pg.Grid):
    """
    A 2D grid of polygons, each given by its nodes in counterclockwise order.
    """

    def __init__(
        self, nodes: np.ndarray, cell_nodes: list[np.ndarray], name: str = "PolygonGrid"
    ) -> None:
        """
        Constructor for the 2D polygonal grid.

        Args:
            nodes (np.ndarray): The node coordinates, of shape (3, num_nodes).
            cell_nodes (list[np.ndarray]): Groups of cells with the same number of
                nodes. Each array has shape (num_nodes_per_cell, num_cells) and lists
                the nodes of each cell in counterclockwise order. Every node must be a
                vertex of at least one cell.
            name (str): Name of grid.

        Raises:
            ValueError: If a node is not a vertex of any cell.
        """
        # Every node must be a vertex of a cell
        node_is_in_cn = np.zeros(nodes.shape[1], dtype=bool)
        for group in cell_nodes:
            node_is_in_cn[group.ravel()] = True
        if not np.all(node_is_in_cn):
            raise ValueError("Every node must be a vertex of at least one cell.")

        face_nodes, cell_faces = self.compute_connectivity(cell_nodes)
        super().__init__(2, nodes, face_nodes, cell_faces, name)

    def compute_connectivity(
        self, cell_nodes: list[np.ndarray]
    ) -> tuple[sps.csc_array, sps.csc_array]:
        """
        Compute the face-node and cell-face connectivity of the polygons.

        The faces are the edges between consecutive nodes of each cell, numbered in
        lexicographic order of their (lower, higher) node indices. A face has positive
        orientation in a cell if the counterclockwise edge runs from the lower to the
        higher node index.

        Args:
            cell_nodes (list[np.ndarray]): Groups of cells with the same number of
                nodes. Each array has shape (num_nodes_per_cell, num_cells) and lists
                the nodes of each cell in counterclockwise order.

        Returns:
            tuple[sps.csc_array, sps.csc_array]: The face-node and the cell-face
            connectivity matrices.
        """
        # The edges of each cell run from one node to the next, counterclockwise
        start = np.concatenate([nodes.ravel("F") for nodes in cell_nodes])
        end = np.concatenate(
            [np.roll(nodes, -1, axis=0).ravel("F") for nodes in cell_nodes]
        )
        n_edges = np.concatenate(
            [np.full(nodes.shape[1], nodes.shape[0]) for nodes in cell_nodes]
        )

        # Faces are the unique edges, from the lower to the higher node index. Each edge
        # is encoded as a single integer key, which sorts in the same order as (lower,
        # higher)
        lower, higher = np.minimum(start, end), np.maximum(start, end)
        n_nodes = int(higher.max()) + 1
        keys, cf_indices = np.unique(
            lower.astype(np.int64) * n_nodes + higher, return_inverse=True
        )
        faces = np.vstack(np.divmod(keys, n_nodes))
        cf_indptr = np.concatenate(([0], np.cumsum(n_edges)))
        cell_faces = sps.csc_array((np.sign(end - start), cf_indices, cf_indptr))

        fn_indptr = np.arange(0, faces.size + 1, 2)
        face_nodes = sps.csc_array((np.ones(faces.size), faces.ravel("F"), fn_indptr))

        return face_nodes, cell_faces
