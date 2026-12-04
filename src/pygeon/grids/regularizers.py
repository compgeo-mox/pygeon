"""Grid regularization utilities to improve mesh quality."""

import numpy as np
import scipy.sparse as sps

import pygeon as pg


def lloyd_regularization(sd: pg.VoronoiGrid, num_iter: int) -> pg.VoronoiGrid:
    """
    Perform Lloyd's relaxation on the Voronoi grid. The topology of the grid is not
    preserved.

    Args:
        sd (pg.VoronoiGrid): The Voronoi grid to relax.
        num_iter (int): The number of regularization iterations.

    Returns:
        pg.VoronoiGrid: The regularized Voronoi grid.
    """
    # Perform Lloyd's algorithm
    for _ in np.arange(num_iter):
        sd = pg.VoronoiGrid(vrt=sd.cell_centers)
        sd.compute_geometry()
    return sd


def graph_laplace_regularization(sd: pg.Grid, sliding: bool = True) -> pg.Grid:
    """
    Perform Laplace regularization on the grid by solving a graph laplacian over the
    face-ridges in 2D and ridge-peaks in 3D. The topology of the grid is preserved.

    Args:
        sd (pg.Grid): The grid to regularize.
        sliding (bool): If True, the boundary nodes slide along the sides of the
            bounding box, otherwise they are fixed. Defaults to True.

    Returns:
        pg.Grid: The Laplace regularized grid.

    Raises:
        ValueError: If the dimension is not 1, 2 or 3.
    """
    # Construct the Laplacian matrix
    match sd.dim:
        case 1:
            # The nodes of a cell are the ones of its faces, which do not need to
            # have the same index
            incidence = sd.face_nodes @ sd.cell_faces
        case 2:
            tags = sd.tags["domain_boundary_faces"]
            incidence = sd.face_ridges[:, np.logical_not(tags)]
        case 3:
            tags = sd.tags["domain_boundary_ridges"]
            incidence = sd.ridge_peaks[:, np.logical_not(tags)]
        case _:
            raise ValueError("The dimension must be 1, 2, or 3.")

    A = incidence @ incidence.T
    A = sps.kron(sps.eye_array(sd.dim), A).tocsc()

    # Assemble right-hand side
    b = -A @ sd.nodes[: sd.dim, :].ravel()

    ess = np.tile(sd.tags["domain_boundary_nodes"], sd.dim)
    u = compute_displacement(sd, A, b, sd.nodes, None if sliding else ess)
    return create_displaced_grid(sd, u)


def graph_laplace_dual_regularization(
    sd: pg.Grid, sliding: bool = True
) -> pg.VoronoiGrid:
    """
    Perform Laplace regularization on the dual grid by solving a graph laplacian over
    the cell-faces. A Voronoi grid is constructed based on the new cell centers. The
    topology of the grid is not preserved.

    Args:
        sd (pg.Grid): The grid to regularize.
        sliding (bool): If True, the boundary nodes slide along the sides of the
            bounding box, otherwise they are fixed. Defaults to True.

    Returns:
        pg.VoronoiGrid: The regularized Voronoi grid.
    """
    # ghost cells at the boundary
    bd_faces = sd.tags["domain_boundary_faces"]

    # create the new ghost cells based on the boundary faces
    ghost_cells = sps.diags(bd_faces, dtype=int).tocsc()
    ghost_cells = ghost_cells[:, sps.find(ghost_cells)[1]]

    # consider the sign of the normal vector at the boundary and switch it
    ghost_cells.eliminate_zeros()
    ghost_cells.data = -sd.cell_faces[bd_faces].tocsr().data

    incidence = sps.hstack([sd.cell_faces, ghost_cells])

    A = incidence.T @ incidence
    A = sps.kron(sps.eye_array(sd.dim), A).tocsc()

    # Assemble right-hand side
    centers = np.hstack((sd.cell_centers, sd.face_centers[:, bd_faces]))
    b = -A @ centers[: sd.dim].ravel()

    # compute the new cell centers
    ess = np.tile(
        np.hstack(
            (
                np.zeros(sd.num_cells, dtype=bool),
                np.ones(ghost_cells.shape[1], dtype=bool),
            )
        ),
        sd.dim,
    )
    u = compute_displacement(sd, A, b, centers, None if sliding else ess)
    cell_centers = centers[: sd.dim] + u

    # build a voronoi grid based on the new cell centers
    return pg.VoronoiGrid(vrt=cell_centers)


def elasticity_regularization(
    sd: pg.Grid, spring_const: float = 1, key: str = "reg", sliding: bool = True
) -> pg.Grid:
    """
    Regularize the grid using the elasticity regularization. The topology of the grid is
    preserved, but geometry is not recomputed.

    Args:
        sd (pg.Grid): The grid to regularize.
        spring_const (float): The spring constant, Defaults to 1.
        key (str): The key for the discretization, Defaults to "reg".
        sliding (bool): If True, the boundary nodes slide along the sides of the
            bounding box, otherwise they are fixed. Defaults to True.

    Returns:
        pg.Grid: The regularized grid.
    """
    discr = pg.VecVLagrange1(key)
    A = discr.assemble_stiff_matrix_elasticity(sd)
    M = discr.assemble_mass_matrix(sd)

    # Assemble right-hand side
    nodes, cells, _ = sps.find(sd.cell_nodes())
    forces = spring_const * (sd.cell_centers[:, cells] - sd.nodes[:, nodes])
    force_list = [
        np.bincount(nodes, weights=forces[ind, :]) for ind in np.arange(sd.dim)
    ]
    b = M @ np.hstack(force_list)

    ess = np.tile(sd.tags["domain_boundary_nodes"], sd.dim)
    u = compute_displacement(sd, A, b, sd.nodes, None if sliding else ess)
    return create_displaced_grid(sd, u)


def compute_displacement(
    sd: pg.Grid,
    A: sps.csc_matrix,
    b: np.ndarray,
    coords: np.ndarray,
    ess: np.ndarray | None = None,
) -> np.ndarray:
    """
    Solve the regularizing system to compute the displacement field.

    Args:
        sd (pg.Grid): The grid to regularize.
        A (sps.csc_matrix): The system matrix.
        b (np.ndarray): The right-hand side.
        coords (np.ndarray): The coordinates of the nodes in the graph.
        ess (np.ndarray | None): The fixed degrees of freedom. Defaults to None, the
            components normal to the sides of the bounding box of coords, so that the
            boundary nodes slide along them.

    Returns:
        np.ndarray: The displacement field, of shape (dim, num_nodes).
    """
    # Set the essential dofs for the sliding boundary
    if ess is None:
        box_min = np.min(coords, axis=1)
        box_max = np.max(coords, axis=1)

        bdry = [
            np.isclose(coords[ind, :], box_min[ind])
            + np.isclose(coords[ind, :], box_max[ind])
            for ind in np.arange(sd.dim)
        ]

        ess = np.hstack(bdry)

    # Solve the regularizing system
    ls = pg.LinearSystem(A, b)
    ls.flag_ess_bc(ess, np.zeros_like(ess, dtype=float))
    u = ls.solve()
    return u.reshape((sd.dim, -1))


def create_displaced_grid(sd: pg.Grid, u: np.ndarray) -> pg.Grid:
    """
    Move the nodes according to a displacement field. The geometry is not recomputed.

    Args:
        sd (pg.Grid): The grid to displace.
        u (np.ndarray): The displacement field.

    Returns:
        pg.Grid: The displaced grid.
    """
    nodes = sd.nodes.copy()
    nodes[: sd.dim, :] += u
    return pg.Grid(sd.dim, nodes, sd.face_nodes, sd.cell_faces, sd.name)
