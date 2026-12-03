"""Module for the Voronoi grid generation."""

from typing import Any, Tuple

import numpy as np
import porepy as pp
import scipy.sparse as sps
import scipy.spatial

import pygeon as pg


class VoronoiGrid(pg.Grid):
    """A Voronoi grid."""

    def __init__(
        self,
        num_pts: int | None = None,
        vrt: np.ndarray | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize a VoronoiGrid on the unit square.

        The cells of the seeds are bounded by adding ghost seeds. If all seeds are
        strictly inside the unit square, the ghost seeds are their reflections across
        the four sides of the square, so that the cells fill the square exactly. If some
        seeds lie on the boundary, the ghost seeds are four far corners and the cells
        are cut to the unit square with levelset remeshing.

        Args:
            num_pts (int | None): The number of internal seed points, generated at
                random when vrt is None. Defaults to None.
            vrt (np.ndarray | None): The seed points in the unit square.
                Defaults to None.
            **kwargs: Additional keyword arguments: "seed" for the random number
                generator, "tol" for the check that vrt is in the unit square and for
                detecting seeds on its boundary, and "name" of the grid.

        Raises:
            ValueError: If neither num_pts nor vrt is given, or if vrt is not in the
                unit square.
        """
        self.dim = 2
        tol = kwargs.get("tol", 1e-8)
        # Generate the internal seed points for the Voronoi grid
        if vrt is None:
            if num_pts is None:
                raise ValueError("Either num_pts or vrt must be given")
            vrt = self.generate_internal_pts(num_pts, **kwargs)
        else:
            if np.any(vrt[:2] < -tol) or np.any(vrt[:2] > 1 + tol):
                raise ValueError("Points must be in the unit square")
        self.seeds = np.vstack((vrt[:2, :], np.zeros(vrt.shape[1])))
        self.num_seeds = self.seeds.shape[1]

        # We use level sets if there are seeds on the boundary and mirror otherwise.
        seeds_2d = self.seeds[:2]
        has_bdry_seeds = np.any(seeds_2d <= tol) or np.any(seeds_2d >= 1 - tol)
        if has_bdry_seeds:
            # Place ghost seeds at four far corners, which bound the cells of the seeds
            ghost_seeds = np.array(
                [
                    [-2.0, 3.0, 3.0, -2.0],
                    [-2.0, -2.0, 3.0, 3.0],
                ]
            )
        else:
            ghost_seeds = self.mirror_seeds()

        # Use Scipy to generate the Voronoi grid
        vor = scipy.spatial.Voronoi(np.hstack((seeds_2d, ghost_seeds)).T)

        # Construct the grid topology and add the third coordinate to the nodes
        vertices = self.grid_topology(vor)
        self.nodes = np.vstack((vertices, np.zeros(vertices.shape[1])))

        if has_bdry_seeds:
            self.cut_to_unit_square()

        name = kwargs.get("name", "VoronoiGrid")
        super().__init__(self.dim, self.nodes, self.face_nodes, self.cell_faces, name)

    def mirror_seeds(self) -> np.ndarray:
        """
        Reflects the seeds, which are strictly inside the unit square, across its four
        sides.

        Returns:
            np.ndarray: The reflected seeds, of shape (2, 4 * num_seeds).
        """
        seeds = self.seeds[:2]
        return np.hstack(
            [
                np.vstack((-seeds[0], seeds[1])),
                np.vstack((2 - seeds[0], seeds[1])),
                np.vstack((seeds[0], -seeds[1])),
                np.vstack((seeds[0], 2 - seeds[1])),
            ]
        )

    def cut_to_unit_square(self) -> None:
        """
        Cuts the grid, which covers the unit square, to the square with levelset
        remeshing, and removes the cells outside of it. Updates self.nodes,
        self.face_nodes, and self.cell_faces, and reorders self.seeds to match the
        new numbering of the cells.
        """
        sd = pg.Grid(
            self.dim, self.nodes, self.face_nodes, self.cell_faces, "VoronoiGrid"
        )

        # Add the bounding box with the levelset remesh function
        sd = pg.levelset_remesh(sd, lambda pt: pt[0])
        sd = pg.levelset_remesh(sd, lambda pt: pt[1])
        sd = pg.levelset_remesh(sd, lambda pt: pt[0] - 1)
        sd = pg.levelset_remesh(sd, lambda pt: pt[1] - 1)
        sd.compute_geometry()

        # Partition the grid removing the elements outside the bounding box
        ind = np.logical_and.reduce(
            (
                sd.cell_centers[0] > 0,
                sd.cell_centers[0] < 1,
                sd.cell_centers[1] > 0,
                sd.cell_centers[1] < 1,
            )
        )
        [_, sd_part], _, _ = pp.partition.partition_grid(sd, ind.astype(int))

        self.nodes = sd_part.nodes
        self.face_nodes = sd_part.face_nodes
        self.cell_faces = sd_part.cell_faces

        # The remeshing renumbers the cells. Each cell is convex, so its center lies
        # inside it and its nearest seed is the seed that generates it.
        centers = sd.cell_centers[:2, sd_part.parent_cell_ind]
        _, seed_of_cell = scipy.spatial.KDTree(self.seeds[:2].T).query(centers.T)
        self.seeds = self.seeds[:, seed_of_cell]

    def generate_internal_pts(self, num_pts: int, **kwargs: Any) -> np.ndarray:
        """
        Generate random internal points in the unit square.

        Args:
            num_pts (int): The number of points to generate.
            **kwargs: Additional keyword arguments, "seed" for the random number
                generator.

        Returns:
            np.ndarray: The generated internal points, of shape (2, num_pts).
        """
        seed = kwargs.get("seed", None)
        if seed is not None:
            np.random.seed(seed)

        return np.random.rand(2, num_pts)

    def grid_topology(self, vor: scipy.spatial.Voronoi) -> np.ndarray:
        """
        Computes the grid topology from a Voronoi diagram in 2D or 3D.

        Each Voronoi face is shared by the two neighboring seeds. Only the Voronoi faces
        that bound a cell of the first num_seeds seeds are kept. Cell j is generated by
        seed j. Scipy calls the Voronoi faces "ridges", so their seeds and vertices are
        given by vor.ridge_points and vor.ridge_vertices.

        It uses self.dim and self.num_seeds, so a subclass must set them before
        calling this method. It sets self.face_nodes and self.cell_faces.

        Args:
            vor (scipy.spatial.Voronoi): The Voronoi diagram, in which the first
                num_seeds points generate the cells and the rest are ghost seeds.

        Returns:
            np.ndarray: The coordinates of the vertices that are nodes of the grid, in
            the coordinates of the Voronoi diagram, of shape (dim, num_nodes).
        """
        face_seeds, face_vertices = self.filter_voronoi_faces(vor)

        # Each face is oriented by the vector from its first seed to its second seed
        face_vector = (vor.points[face_seeds[:, 1]] - vor.points[face_seeds[:, 0]]).T

        all_vertices = vor.vertices.T
        face_nodes = self.compute_face_nodes(all_vertices, face_vertices, face_vector)
        vertices, self.face_nodes = self.remove_unused_vertices(
            all_vertices, face_nodes
        )

        self.cell_faces = self.compute_cell_faces(vertices, face_seeds, face_vector)

        return vertices

    def filter_voronoi_faces(
        self, vor: scipy.spatial.Voronoi
    ) -> Tuple[np.ndarray, list[np.ndarray]]:
        """
        Keeps the Voronoi faces that bound a cell.

        Args:
            vor (scipy.spatial.Voronoi): The Voronoi diagram, in which the first
                num_seeds points generate the cells and the rest are ghost seeds.

        Returns:
            tuple[np.ndarray, list[np.ndarray]]: The two seeds of each kept Voronoi
            face, of shape (num_faces, 2), and the indices of the Voronoi vertices of
            each kept Voronoi face.
        """
        face_seeds = np.asarray(vor.ridge_points)

        # Keep the Voronoi faces that neighbor at least one internal cell
        keep_face = np.flatnonzero(np.any(face_seeds < self.num_seeds, axis=1))
        face_seeds = face_seeds[keep_face]
        face_vertices = [np.asarray(vor.ridge_vertices[r]) for r in keep_face]
        assert all(np.all(fv >= 0) for fv in face_vertices), (
            "A cell is unbounded, the ghost seeds do not enclose the domain"
        )

        return face_seeds, face_vertices

    def compute_face_nodes(
        self,
        vertices: np.ndarray,
        face_vertices: list[np.ndarray],
        face_vector: np.ndarray,
    ) -> sps.csc_array:
        """
        Computes the face-node connectivity.

        In 2D, the two nodes of each face are sorted, as pg.Grid stores them, and
        compute_cell_faces derives the orientation from this order. In 3D, the nodes
        of each face are ordered counterclockwise around the vector between its seeds,
        so that the face normal is aligned with it.

        Args:
            vertices (np.ndarray): The coordinates of all Voronoi vertices, of shape
                (dim, num_vertices).
            face_vertices (list[np.ndarray]): The indices of the Voronoi vertices of
                each face.
            face_vector (np.ndarray): The vector from the first to the second seed of
                each face, of shape (dim, num_faces).

        Returns:
            sps.csc_array: The face-node connectivity.
        """
        match self.dim:
            case 2:
                fn_indices = np.sort(np.vstack(face_vertices), axis=1).ravel()
            case 3:
                fn_indices = self.order_convex_polygons(
                    vertices, face_vertices, face_vector
                )
            case _:
                raise ValueError("The dimension must be 2 or 3.")

        fn_indptr = np.hstack((0, np.cumsum([fv.size for fv in face_vertices])))
        return sps.csc_array((np.ones_like(fn_indices), fn_indices, fn_indptr))

    def order_convex_polygons(
        self,
        vertices: np.ndarray,
        face_vertices: list[np.ndarray],
        face_normals: np.ndarray,
    ) -> np.ndarray:
        """
        Orders the vertices of convex planar polygons counterclockwise around their
        normal vectors. We use the fact that the normals are known and the polygons are
        planar.

        Args:
            vertices (np.ndarray): The coordinates of all vertices, of shape
                (3, num_vertices).
            face_vertices (list[np.ndarray]): The indices of the vertices of each
                polygon.
            face_normals (np.ndarray): A vector normal to each polygon, of shape
                (3, num_faces), not necessarily of unit length.

        Returns:
            np.ndarray: The vertex indices of all polygons, ordered counterclockwise
            within each polygon, with the polygons in their original order.
        """
        num_face_nodes = np.array([fv.size for fv in face_vertices])
        faces = np.repeat(np.arange(num_face_nodes.size), num_face_nodes)
        start_node = np.hstack((0, np.cumsum(num_face_nodes)[:-1]))
        vertex_ind = np.hstack(face_vertices)

        # Compute the vectors from the centers to the vertices. These lie in the
        # planes of the polygons, since the Voronoi faces are planar.
        unit_normals = face_normals / np.linalg.norm(face_normals, axis=0)
        pts = vertices[:, vertex_ind]
        face_centers = np.add.reduceat(pts, start_node, axis=1) / num_face_nodes
        rel_pts = pts - face_centers[:, faces]

        # Construct an in-plane basis for each polygon, using the vertex furthest
        # from its center. The stable lexsort picks the first one in case of ties.
        norms = np.linalg.norm(rel_pts, axis=0)
        furthest = np.lexsort((-norms, faces))[start_node]
        tau_1 = rel_pts[:, furthest] / norms[furthest]
        tau_2 = np.cross(unit_normals, tau_1, axis=0)

        # Compute the local angle for each face-node pair
        angles = np.arctan2(
            np.sum(tau_2[:, faces] * rel_pts, axis=0),
            np.sum(tau_1[:, faces] * rel_pts, axis=0),
        )

        # Sort the vertices of each polygon by their angle in its basis
        return vertex_ind[np.lexsort((angles, faces))]

    def remove_unused_vertices(
        self, all_vertices: np.ndarray, face_nodes: sps.csc_array
    ) -> Tuple[np.ndarray, sps.csc_array]:
        """
        Removes the Voronoi vertices that are not a node of any face, such as the
        vertices between ghost seeds, and renumbers the remaining vertices.

        Args:
            all_vertices (np.ndarray): The coordinates of all Voronoi vertices, of
                shape (dim, num_vertices).
            face_nodes (sps.csc_array): The face-node connectivity in terms of the
                Voronoi vertices.

        Returns:
            tuple[np.ndarray, sps.csc_array]: The coordinates of the used vertices, of
            shape (dim, num_nodes), and the renumbered face-node connectivity.
        """
        keep_vertex, new_indices = np.unique(face_nodes.indices, return_inverse=True)
        new_face_nodes = sps.csc_array(
            (face_nodes.data, new_indices, face_nodes.indptr)
        )
        return all_vertices[:, keep_vertex], new_face_nodes

    def compute_cell_faces(
        self, vertices: np.ndarray, face_seeds: np.ndarray, face_vector: np.ndarray
    ) -> sps.csc_array:
        """
        Computes the cell-face connectivity.

        The normal of each face points out of the cell of its first seed and into
        the cell of its second seed. The ghost seeds have no cell.

        Args:
            vertices (np.ndarray): The coordinates of the vertices that are nodes of
                the grid, in the coordinates of the Voronoi diagram, of shape
                (dim, num_nodes).
            face_seeds (np.ndarray): The two seeds of each face, of shape
                (num_faces, 2).
            face_vector (np.ndarray): The vector from the first to the second seed of
                each face, of shape (dim, num_faces).

        Returns:
            sps.csc_array: The cell-face connectivity.
        """
        num_faces = self.face_nodes.shape[1]

        match self.dim:
            case 2:
                # The normal is the tangent rotated clockwise
                fn_ind = self.face_nodes.indices.reshape((-1, 2))
                tangent = vertices[:, fn_ind[:, 1]] - vertices[:, fn_ind[:, 0]]
                normal = np.vstack((tangent[1], -tangent[0]))
                orientation = np.sign(np.einsum("ij,ij->j", normal, face_vector))
            case 3:
                # compute_face_nodes aligned the normal with face_vector
                orientation = np.ones(num_faces)
            case _:
                raise ValueError("The dimension must be 2 or 3.")

        faces = np.tile(np.arange(num_faces), 2)
        cells = face_seeds.ravel("F")
        data = np.hstack((orientation, -orientation)).astype(int)

        # Remove connectivity with a ghost cell for the boundary faces.
        is_cell = cells < self.num_seeds
        return sps.csc_array((data[is_cell], (faces[is_cell], cells[is_cell])))


class DualVoronoiGrid(VoronoiGrid):
    """
    The dual Voronoi grid of a simplicial grid, generated by its internal nodes.
    """

    def __init__(self, sd: pg.Grid, **kwargs: Any) -> None:
        """
        Initialize a DualVoronoiGrid from a simplicial grid.

        The seeds are the internal nodes of sd. The cells next to the boundary are
        bounded by ghost seeds, which are reflections of seeds across the planes of
        the boundary faces. Initially, for each boundary face, the node of its cell
        that is opposite the face is reflected, if it is a seed. Then, as long as a
        cell crosses a boundary plane, its seed is reflected across that plane and the
        Voronoi diagram is recomputed. sd must be a convex polytope, and the cells
        therefore cover sd exactly.

        The Voronoi diagram is computed in the plane of sd, using its rotation matrix,
        so sd may be embedded in a higher-dimensional space.

        Args:
            sd (pg.Grid): The simplicial grid of a convex polytope, in 2D or 3D, with
                its geometry computed.
            **kwargs: Additional keyword arguments: "tol" for detecting nodes of sd and
                cells that cross a boundary plane, "max_iter" for the maximum number of
                times the Voronoi diagram is computed (default 10), and "name" of the
                grid.

        Raises:
            ValueError: If sd is not a convex polytope.
            RuntimeError: If some cells still cross a boundary plane after max_iter
                Voronoi diagrams.
        """
        self.dim = sd.dim
        self.seeds = sd.nodes[:, ~sd.tags["domain_boundary_nodes"]]
        self.num_seeds = self.seeds.shape[1]

        tol = kwargs.get("tol", 1e-8)
        max_iter = kwargs.get("max_iter", 10)

        plane_normals, plane_offsets, face_plane = self.compute_boundary_planes(sd)

        if np.any(plane_normals.T @ sd.nodes > plane_offsets[:, None] + tol):
            raise ValueError("sd must be a convex polytope")

        reflect_array = self.compute_plane_seed_array(sd, face_plane)

        # A point in the plane of sd, so that rotating relative to it keeps the offset
        # of the plane from the origin
        origin = sd.nodes[:, [0]]

        for _ in range(max_iter):
            ghost_seeds = self.reflect_seeds(
                reflect_array, plane_normals, plane_offsets
            )
            pts = sd.rotation_matrix @ (np.hstack((self.seeds, ghost_seeds)) - origin)
            vor = scipy.spatial.Voronoi(pts.T)

            vertices = self.grid_topology(vor)
            self.nodes = sd.rotation_matrix.T @ vertices + origin

            # Reflect the seeds of the cells that cross a boundary plane
            crossing_cells = self.find_crossing_cells(plane_normals, plane_offsets, tol)
            new_reflect = crossing_cells > reflect_array
            if new_reflect.nnz == 0:
                break
            reflect_array = reflect_array + new_reflect
        else:
            raise RuntimeError(
                f"Some cells still cross a boundary plane after {max_iter} Voronoi "
                "diagrams."
            )

        name = kwargs.get("name", "DualVoronoiGrid")
        pg.Grid.__init__(
            self, self.dim, self.nodes, self.face_nodes, self.cell_faces, name
        )

    def compute_boundary_planes(
        self, sd: pg.Grid
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes the planes that contain the boundary faces of sd.

        Args:
            sd (pg.Grid): The simplicial grid, with its geometry computed.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: The outward unit normal of
            each plane, of shape (3, num_planes), the offset of each plane, such that
            the plane is given by normal @ x = offset, and the plane of each boundary
            face.
        """
        b_faces = sd.tags["domain_boundary_faces"]

        # Compute the outward unit normal and the offset of each boundary face
        orientation = sd.cell_faces.sum(axis=1)[b_faces]
        unit_normals = (
            orientation * sd.face_normals[:, b_faces] / sd.face_areas[b_faces]
        )
        offsets = np.einsum("ij,ij->j", unit_normals, sd.face_centers[:, b_faces])

        # Group the boundary faces by the plane that contains them. Adding zero
        # turns -0.0 into 0.0, so that np.unique identifies them.
        plane_keys = np.round(np.vstack((unit_normals, offsets)), decimals=10) + 0.0
        _, plane_face, face_plane = np.unique(
            plane_keys, axis=1, return_index=True, return_inverse=True
        )

        return unit_normals[:, plane_face], offsets[plane_face], face_plane

    def compute_plane_seed_array(
        self, sd: pg.Grid, face_plane: np.ndarray
    ) -> sps.csc_array:
        """
        For each boundary face, connects the opposite node to the plane in which it is
        to be reflected. Opposite nodes on the boundary are skipped, since they are not
        seeds.

        Args:
            sd (pg.Grid): The simplicial grid.
            face_plane (np.ndarray): The plane of each boundary face.

        Returns:
            sps.csc_array: A boolean array of shape (num_planes, num_seeds), which is
                True if the seed is to be reflected across the plane.
        """
        b_faces = sd.tags["domain_boundary_faces"]

        # Find the node opposite each boundary face, which has one cell and thus one
        # entry in its row, starting at indptr
        opposite_nodes = sd.compute_opposite_nodes().tocsr()
        opposite = opposite_nodes.data[opposite_nodes.indptr[:-1][b_faces]]

        reflect = sps.csc_array(
            (np.ones(opposite.size, dtype=bool), (face_plane, opposite)),
            shape=(face_plane.max() + 1, sd.num_nodes),
        )

        # Keep the columns of the seeds, in the same order as self.seeds
        return reflect[:, ~sd.tags["domain_boundary_nodes"]]

    def reflect_seeds(
        self,
        reflect: sps.csc_array,
        plane_normals: np.ndarray,
        plane_offsets: np.ndarray,
    ) -> np.ndarray:
        """
        Reflects seeds across planes.

        Args:
            reflect (sps.csc_array): A boolean array of shape (num_planes,
                num_seeds), which is True if the seed is to be reflected across the
                plane.
            plane_normals (np.ndarray): The unit normal of each plane, of shape
                (3, num_planes).
            plane_offsets (np.ndarray): The offset of each plane.

        Returns:
            np.ndarray: The reflected seeds, of shape (3, num_reflections).
        """
        plane_ind, seed_ind, _ = sps.find(reflect)

        seed_coords = self.seeds[:, seed_ind]
        normals = plane_normals[:, plane_ind]
        dist = plane_offsets[plane_ind] - np.einsum("ij,ij->j", normals, seed_coords)

        return seed_coords + 2 * dist * normals

    def find_crossing_cells(
        self, plane_normals: np.ndarray, plane_offsets: np.ndarray, tol: float
    ) -> sps.csc_array:
        """
        Finds the cells that have a node beyond a boundary plane.

        Args:
            plane_normals (np.ndarray): The outward unit normal of each plane, of
                shape (3, num_planes).
            plane_offsets (np.ndarray): The offset of each plane.
            tol (float): The distance beyond a plane from which a node counts as
                crossing it.

        Returns:
            sps.csc_array: A boolean array of shape (num_planes, num_seeds), which is
            True if the cell of the seed crosses the plane.
        """
        node_is_outside = plane_normals.T @ self.nodes > plane_offsets[:, None] + tol

        return sps.csc_array(node_is_outside) @ self.cell_nodes()
