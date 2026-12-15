"""Grid class for the pygeon package."""

import copy
from typing import Any, Tuple

import numpy as np
import porepy as pp
import scipy.sparse as sps

import pygeon as pg
from pygeon.utils.weak_cache import clear_weak_cache

"""
Acknowledgments:
    The functionalities related to the ridge computations are modified from
    github.com/anabudisa/md_aux_precond developed by Ana Budiša and Wietse M. Boon.
"""


class Grid(pp.Grid):
    """
    Grid of PyGeoN, extending ``pp.Grid``.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Initialize a Grid object.

        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.
        """
        super().__init__(*args, **kwargs)
        self.face_nodes: sps.csc_array
        self.cell_faces: sps.csc_array

    def compute_geometry(self) -> None:
        """
        Defines grid entities of codim 2 and 3.

        The entities are referred to by their codimension:
        0: "cells"
        1: "faces"
        2: "ridges"
        3: "peaks"

        The results cached for this grid by the discretizations are dropped, so that
        they are recomputed on the new geometry.
        """
        clear_weak_cache(self)

        # We only invoke the porepy routine if it hasn't already been computed.
        if "Compute geometry" not in self.history:
            super().compute_geometry()

        self.compute_rotation_matrix()
        self.compute_ridges()

        self.compute_edge_properties()
        self.compute_mesh_size()

        self.cell_faces = sps.csc_array(self.cell_faces)
        self.cell_faces.sort_indices()
        self.face_ridges.sort_indices()
        self.ridge_peaks.sort_indices()
        self.edge_nodes.sort_indices()

    def num_entities(self) -> np.ndarray:
        """
        Returns the number of geometric entities, ordered by the dimension of the
        entity as [0, 1, 2, 3]. For a grid of dimension d, the entry d contains the
        cells, d - 1 the faces, d - 2 the ridges and d - 3 the peaks, while the
        entries above d are zero. Since the entities of codimension larger than d
        are counted as zero, the entries above d are obtained by a cyclic shift.

        Returns:
            np.ndarray: The number of entities per dimension, of size 4.
        """
        num_entities = [self.num_peaks, self.num_ridges, self.num_faces, self.num_cells]
        return np.roll(num_entities, self.dim - 3)

    def compute_ridges(self) -> None:
        """
        Computes the ridges of the grid and assigns the following attributes:

        - num_ridges: number of ridges
        - num_peaks: number of peaks
        - face_ridges: connectivity between each face and ridge
        - ridge_peaks: connectivity between each ridge and peak
        - tags['tip_ridges']: tags for entities at fracture tips
        - tags['tip_peaks']: tags for entities at fracture tips
        """
        match self.dim:
            case 3:
                self._compute_ridges_3d()
            case 2:
                self._compute_ridges_2d()
            case 0 | 1:
                self._compute_ridges_01d()

        self.tag_ridges()

    def _compute_ridges_01d(self) -> None:
        """
        Assign the number of ridges, number of peaks, and connectivity matrices to a
        grid of dimension 0 or 1.
        """
        self.num_peaks = 0
        self.num_ridges = 0
        self.ridge_peaks = sps.csc_array((self.num_peaks, self.num_ridges), dtype=int)
        self.face_ridges = sps.csc_array((self.num_ridges, self.num_faces), dtype=int)

    def _compute_ridges_2d(self) -> None:
        """
        Assign the number of ridges, number of peaks, and connectivity matrices to a
        grid of dimension 2.
        """
        self.num_peaks = 0
        self.num_ridges = self.num_nodes
        self.ridge_peaks = sps.csc_array((self.num_peaks, self.num_ridges), dtype=int)

        # We compute the face tangential by mapping the face normal to a reference grid
        # in the xy-plane, rotating locally, and mapping back.
        R = self.rotation_matrix
        loc_rot = np.array([[0.0, -1.0], [1.0, 0.0]])
        rot = R.T @ loc_rot @ R
        rotated_normal = rot @ self.face_normals

        # The face-ridge orientation is determined by whether the rotated normal
        # coincides with the difference vector between the ridges.
        face_ridges = self.face_nodes.copy().astype(int)
        face_ridges.data[::2] *= -1
        face_tangents = self.nodes @ face_ridges

        orients = np.sign(np.sum(rotated_normal * face_tangents, axis=0))

        self.face_ridges = face_ridges @ sps.diags_array(orients)

    def _compute_ridges_3d(self) -> None:
        """
        Assign the number of ridges, number of peaks, and connectivity matrices to a
        grid of dimension 3.
        """
        self.num_peaks = self.num_nodes

        # Pre-allocation
        ridges = np.empty((2, self.face_nodes.nnz), dtype=int)

        # Define ridges between each pair of nodes assuming ordering in face_nodes is
        # done according to right-hand rule
        ridges[0] = self.face_nodes.indices
        ridges[1] = np.roll(ridges[0], -1)
        ridges[1, self.face_nodes.indptr[1:] - 1] = ridges[
            0, self.face_nodes.indptr[:-1]
        ]

        # There are as many face-ridge pairs as face-node pairs
        fr_indptr = self.face_nodes.indptr

        # Save orientation of each ridge w.r.t. the face
        orientations = np.sign(ridges[1, :] - ridges[0, :])

        # Ridges are oriented from low to high node indices, i.e. [0,1], [0,2], [1,2].
        # Using np.sort on an array of length 2 is wasteful, so we simply compute the
        # max and min in each column.
        sorted_ridges = np.empty_like(ridges)
        np.minimum(ridges[0], ridges[1], out=sorted_ridges[0])
        np.maximum(ridges[0], ridges[1], out=sorted_ridges[1])

        # Identify the ridges based on unique pairs of peaks. We do this by encoding
        # each index pair as an integer using numpy multi-indexing. Calling unique on
        # an integer array is much faster than comparing pairs of ints.
        ridges_enc = np.ravel_multi_index(sorted_ridges, [self.num_nodes] * 2)
        unique_enc, indices = np.unique(ridges_enc, return_inverse=True)
        ridges = np.vstack(np.unravel_index(unique_enc, [self.num_nodes] * 2))

        self.num_ridges = np.size(ridges, 1)

        # Generate ridge-peak connectivity such that
        # ridge_peaks(i, j) = +/- 1:
        # ridge j points to/away from peak i
        indptr = np.arange(0, ridges.size + 1, 2)
        ind = np.ravel(ridges, order="F")
        data = np.ones(ridges.size)
        data[::2] *= -1
        self.ridge_peaks = sps.csc_array((data, ind, indptr), dtype=int)

        # Generate face_ridges such that
        # face_ridges(i, j) = +/- 1:
        # face j has ridge i with same/opposite orientation
        # with the orientation defined according to the right-hand rule
        self.face_ridges = sps.csc_array((orientations, indices, fr_indptr), dtype=int)

    def tag_ridges(self) -> None:
        """
        Tag the peaks and ridges of the grid located on fracture tips.

        Sets the tags "tip_peaks", "tip_ridges" and "domain_boundary_ridges".
        """
        self.tags["tip_peaks"] = np.zeros(self.num_peaks, dtype=bool)
        fr_bool = self.face_ridges.astype("bool")

        match self.dim:
            case 2:
                self.tags["tip_ridges"] = fr_bool @ self.tags["tip_faces"]
            case 0 | 1 | 3:
                self.tags["tip_ridges"] = np.zeros(self.num_ridges, dtype=bool)

        bd_ridges = fr_bool @ self.tags["domain_boundary_faces"]
        self.tags["domain_boundary_ridges"] = bd_ridges.astype(bool)

    def compute_subvolumes(
        self, return_subsimplices: bool = False
    ) -> Tuple[sps.csc_array, sps.csc_array] | sps.csc_array:
        """
        Compute the subvolumes of the grid.

        Args:
            return_subsimplices (bool): Whether to return the sub-simplices.
                Defaults to False.

        Returns:
            sps.csc_array | tuple[sps.csc_array, sps.csc_array]: The computed
            subvolumes, with each entry [node, cell] describing the signed measure of
            the associated sub-volume, and, with return_subsimplices, the sub-simplices
            as well.
        """
        sub_simplices = sps.csc_array(self.cell_faces.copy().astype(float))

        faces, cells, orient = sps.find(self.cell_faces)

        normals = self.face_normals[:, faces] * orient
        rays = self.face_centers[:, faces] - self.cell_centers[:, cells]

        sub_simplices[faces, cells] = np.sum(normals * rays, axis=0) / self.dim

        nodes_per_face = np.array(self.face_nodes.sum(axis=0)).flatten()
        div_by_nodes_per_face = sps.diags_array(1.0 / nodes_per_face)

        subv: sps.csc_array = self.face_nodes @ div_by_nodes_per_face @ sub_simplices
        if return_subsimplices:
            return subv, sub_simplices
        else:
            return subv

    def compute_simplicial_subgrid(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Creates a subsimplex for each connected (cell, face, ridge) triplet. It connects
        the cell center to the face center and the nodes of the ridge. The triplets are
        returned and the signed volumes of the subsimplices.

        We cannot create a simplicial mesh and rely on compute_geometry because the
        subsimplices may have negative volume.

        Returns:
            Tuple[np.ndarray, np.ndarray]: The (cell, face, ridge) triplets, of shape
            (3, num_subsimplices), and the signed volumes of the subsimplices, of shape
            (num_subsimplices,).

        Raises:
            ValueError: If the grid is zero-dimensional.
        """
        if self.dim == 0:
            raise ValueError("The grid must be at least 1D, not 0D.")

        # Get the face-cell connectivity.
        faces, cells, orient = sps.find(self.cell_faces)

        match self.dim:
            case 1:
                # There are no ridges in 1D so we provide a default value of zero.
                ridges = np.zeros_like(faces)
            case 2 | 3:
                # We expand the (cell, face) pairs to (cell, face, ridge) triplets. For
                # each face in the pair-ordering, we look up its ridges in sub.
                sub = self.face_ridges[:, faces]

                # The ridges are given in the rows, and the columns correspond to the
                # indices of the (cell, face) pairs.
                ridges, pair_ind, fr_orient = sps.find(sub)

                # Expand the arrays using the pair indices.
                cells = cells[pair_ind]
                faces = faces[pair_ind]
                orient = orient[pair_ind]

        triplets = np.vstack([cells, faces, ridges])

        # Next, we compute the normal vector of the subsimplex on the face.
        match self.dim:
            case 1:
                # The face is 0D and therefore not sub-divided
                sub_normals = self.face_normals[:, faces]
            case 2:
                # The face is 1D and divided in two
                sub_normals = self.face_normals[:, faces] / 2
            case 3:
                # The face is 2D and divided into multiple triangles. Each triangle has
                # an area that is computable using a cross product.
                start_nodes = self.ridge_peaks.indices[self.ridge_peaks.indptr[ridges]]
                segment_1 = self.nodes[:, start_nodes] - self.face_centers[:, faces]
                segment_2 = self.edge_tangents[:, ridges]

                sub_normals = np.cross(segment_1, segment_2, axis=0) * fr_orient / 2

        # Compute the signed subvolumes by dot product between the sub-face normal and
        # the line segment connecting the face and cell centers.
        sub_volumes = (
            np.einsum(
                "ij,ij->j",
                self.face_centers[:, faces] - self.cell_centers[:, cells],
                sub_normals * orient,
            )
            / self.dim
        )

        return triplets, sub_volumes

    def compute_opposite_nodes(self, recompute: bool = False) -> sps.csc_array:
        """
        Computes a matrix containing the index of the opposite node
        for every (face, cell) pair. Sets it as an attribute for later use.

        Args:
            recompute (bool): Whether to recompute the opposite nodes.
                Defaults to False.

        Returns:
            sps.csc_array: The index k of the opposite node is in the entry
            (face, cell).

        Raises:
            NotImplementedError: If the grid is not simplicial.
        """
        if recompute or not hasattr(self, "opposite_nodes"):
            cell_nodes = self.cell_nodes()

            if self.dim == 0:
                self.opposite_nodes = sps.csc_array((0, 1), dtype=int)
                return self.opposite_nodes

            if not np.all(cell_nodes.sum(axis=0) == self.dim + 1):
                raise NotImplementedError(
                    "Grid is not simplicial; cannot compute opposite node."
                )

            faces, cells, _ = sps.find(self.cell_faces)

            opposites = cell_nodes[:, cells] - self.face_nodes[:, faces].astype(bool)

            self.opposite_nodes = sps.csc_array((opposites.indices, (faces, cells)))

        return self.opposite_nodes

    def compute_edge_properties(self) -> None:
        """
        Computes and stores the connectivity, the tangent vectors and the lengths of
        the grid edges (1D entities). The edge-node connectivity edge_nodes has the
        entry -1 at the start and 1 at the end of each edge: the cell-face connectivity
        through the nodes of the faces in 1D, face_ridges in 2D, ridge_peaks in 3D.
        """
        match self.dim:
            case 0:
                self.edge_nodes = sps.csc_array((self.num_nodes, 0), dtype=int)
                self.edge_tangents = np.zeros((0, pg.AMBIENT_DIM))
                self.edge_lengths = np.zeros(0)
                self.num_edges = 0
                return
            case 1:
                # The edges are the cells, and their nodes are the ones of the faces,
                # which do not need to have the same index
                self.edge_nodes = sps.csc_array(self.face_nodes @ self.cell_faces)
            case 2:
                self.edge_nodes = self.face_ridges
            case 3:
                self.edge_nodes = self.ridge_peaks

        self.edge_tangents = self.nodes @ self.edge_nodes
        self.edge_lengths = np.sqrt(np.sum(self.edge_tangents**2, axis=0))
        self.num_edges = self.edge_lengths.size

    def compute_mesh_size(self) -> None:
        """
        Computes and stores the typical
        mesh size as the mean of the edge lengths.
        """
        match self.dim:
            case 0:
                self.mesh_size = 0.0
            case 1 | 2 | 3:
                self.mesh_size = float(np.mean(self.edge_lengths))

    def compute_rotation_matrix(self) -> None:
        """
        Computes and stores the rotation matrix that maps the subdomain to the xy-plane
        or x-axis.
        """
        if np.any(self.nodes[self.dim :, :]):
            *_, R, keep_dims, _ = pp.map_geometry.map_grid(self)
            self.rotation_matrix = R[keep_dims, :]
        else:
            self.rotation_matrix = np.eye(self.dim, pg.AMBIENT_DIM)

    def copy(self, keep_history: bool = True) -> "Grid":
        """
        Create a new instance with some attributes deep-copied from the grid.

        Args:
            keep_history (bool): If False, the copy starts with an empty history, so
                that its geometry is computed from scratch by compute_geometry, e.g.,
                after the nodes have been modified. Defaults to True.

        Returns:
            pg.Grid: A copy of the grid, with the attributes added by PyGeoN, when
            already computed, deep-copied as well.
        """
        h = super().copy()
        h.history = list(self.history) if keep_history else []
        h = pg.convert_from_pp(h)

        # Attributes added by PyGeoN, which are copied only if already computed
        copy_attributes = [
            "edge_lengths",
            "edge_nodes",
            "edge_tangents",
            "face_ridges",
            "mesh_size",
            "num_edges",
            "num_peaks",
            "num_ridges",
            "opposite_nodes",
            "ridge_peaks",
            "rotation_matrix",
        ]
        for attr in copy_attributes:
            if hasattr(self, attr):
                setattr(h, attr, copy.deepcopy(getattr(self, attr)))

        return h
