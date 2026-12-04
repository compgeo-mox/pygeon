"""Module for the octagon grid."""

import numpy as np
import scipy.sparse as sps

import pygeon as pg


class OctagonGrid(pg.Grid):
    """
    A structured grid with octagons and squares in the interior
    and triangles near the boundary.
    """

    def __init__(
        self,
        nx: np.ndarray,
        physdims: dict | np.ndarray | None = None,
        name: str = "Octagon grid",
    ) -> None:
        """
        Constructor for the 2D octagonal grid.

        Args:
            nx (np.ndarray): The number of octagons in the x and y directions.
            physdims (dict | np.ndarray | None): The physical dimensions, either
                as a numpy array or a dict with keys "xmin", "xmax", "ymin", and "ymax".
                Defaults to None, the unit square.
            name (str): Name of grid.
        """
        if physdims is None:
            physdims = np.array([1.0, 1.0])

        nodes = self.compute_nodes(nx, physdims)
        face_nodes, cell_faces = self.compute_connectivity(nx)

        super().__init__(2, nodes, face_nodes, cell_faces, name)

    def compute_nodes(self, nx: np.ndarray, physdims: dict | np.ndarray) -> np.ndarray:
        """
        Compute the nodes of an octagon grid.

        Args:
            nx (np.ndarray): The number of octagons in the x and y directions.
            physdims (dict | np.ndarray): Physical dimensions of the grid.

        Returns:
            np.ndarray: Array of node coordinates.
        """
        n_x, n_y = int(nx[0]), int(nx[1])

        # Offset of the octagon vertices from the corners of its bounding unit square
        s = 1.0 / (2 + np.sqrt(2))
        offsets = np.array([s, 1 - s])

        # Two nodes per octagon on each horizontal line, two per octagon on each
        # vertical line, and the four corners of the domain
        x_oct = (np.arange(n_x)[:, None] + offsets).ravel()
        y_oct = (np.arange(n_y)[:, None] + offsets).ravel()
        hx, hy = np.meshgrid(x_oct, np.arange(n_y + 1))
        vx, vy = np.meshgrid(np.arange(n_x + 1), y_oct)

        x = np.concatenate((hx.ravel(), vx.ravel(), [0, n_x, 0, n_x]))
        y = np.concatenate((hy.ravel(), vy.ravel(), [0, 0, n_y, n_y]))
        nodes = np.vstack((x, y, np.zeros_like(x)))

        return self.rescale_nodes(nodes, nx, physdims)

    def rescale_nodes(
        self, nodes: np.ndarray, nx: np.ndarray, physdims: dict | np.ndarray
    ) -> np.ndarray:
        """
        Rescales the given nodes based on the physical dimensions and grid size.

        Args:
            nodes (np.ndarray): The array of nodes to be rescaled.
            nx (np.ndarray): The number of octagons in the x and y directions.
            physdims (dict | np.ndarray): The physical dimensions of the grid.

        Returns:
            np.ndarray: The rescaled nodes.
        """
        if isinstance(physdims, dict):
            xmin, ymin = physdims.get("xmin", 0), physdims.get("ymin", 0)
            lengths = np.array(
                [physdims.get("xmax", 1) - xmin, physdims.get("ymax", 1) - ymin]
            )
        else:
            xmin, ymin, lengths = 0.0, 0.0, np.asarray(physdims)

        nodes[:2] *= (lengths / np.asarray(nx))[:, None]
        nodes[:2] += [[xmin], [ymin]]

        return nodes

    def compute_connectivity(
        self, nx: np.ndarray
    ) -> tuple[sps.csc_array, sps.csc_array]:
        """
        Compute the face-node and cell-face connectivity of the octagon grid.

        Each cell is described by its nodes in counterclockwise order, from which
        :func:`pygeon.polygon_connectivity` derives the faces and their orientations.

        Args:
            nx (np.ndarray): The number of octagons in the x and y directions.

        Returns:
            tuple[sps.csc_array, sps.csc_array]: The face-node and the cell-face
            connectivity matrices.
        """
        n_x, n_y = int(nx[0]), int(nx[1])
        n_hn = 2 * (n_y + 1) * n_x
        n_vn = 2 * n_y * (n_x + 1)

        # Node indices arranged like the grid: the first (left) and second (right) node
        # on each horizontal line, the first (bottom) and second (top) node on each
        # vertical line, and the four domain corners
        h = np.arange(n_hn).reshape(n_y + 1, n_x, 2)
        hf, hs = h[..., 0], h[..., 1]
        v = (n_hn + np.arange(n_vn)).reshape(n_y, 2, n_x + 1)
        vf, vs = v[:, 0], v[:, 1]
        sw, se, nw, ne = n_hn + n_vn + np.arange(4)

        # Nodes of each cell type in counterclockwise order
        cell_types: list[list] = [
            # Octagons
            [
                hf[:-1],
                hs[:-1],
                vf[:, 1:],
                vs[:, 1:],
                hs[1:],
                hf[1:],
                vs[:, :-1],
                vf[:, :-1],
            ],
            # Squares between four octagons
            [vs[:-1, 1:-1], hf[1:-1, 1:], vf[1:, 1:-1], hs[1:-1, :-1]],
            # Triangles along the south, north, west, and east boundaries
            [hs[0, :-1], hf[0, 1:], vf[0, 1:-1]],
            [hs[-1, :-1], vs[-1, 1:-1], hf[-1, 1:]],
            [vs[:-1, 0], hf[1:-1, 0], vf[1:, 0]],
            [vs[:-1, -1], vf[1:, -1], hs[1:-1, -1]],
            # Corner triangles SW, SE, NW, NE
            [
                [sw, se, nw, ne],
                [hf[0, 0], vf[0, -1], vs[-1, 0], hs[-1, -1]],
                [vf[0, 0], hs[0, -1], hf[-1, 0], vs[-1, -1]],
            ],
        ]

        return pg.polygon_connectivity(
            [np.array([np.ravel(n) for n in nodes]) for nodes in cell_types]
        )
