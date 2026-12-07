"""Module for the restriction operators."""

from typing import Any, cast

import numpy as np
import scipy.sparse as sps

import pygeon as pg


def zero_tip_dofs(
    mdg: pg.MixedDimensionalGrid, n_minus_k: int, **kwargs: Any
) -> sps.csc_array | np.ndarray:
    """
    Compute the operator that maps the tip degrees of freedom to zero.

    Args:
        mdg (pg.MixedDimensionalGrid): The mixed-dimensional grid.
        n_minus_k (int): The difference between the dimension and the order of the
            differential form.
        **kwargs: Optional parameters:

            - as_bmat (bool): In case of mixed-dimensional, return the matrix as sparse
              sub-blocks. Defaults to False.

    Returns:
        sps.csc_array | np.ndarray: The operator that maps the tip degrees of freedom
        to zero, or its sparse sub-blocks.
    """
    as_bmat = kwargs.get("as_bmat", False)

    # Pre-allocation of the block-matrix
    is_tip_dof = np.empty(
        shape=(mdg.num_subdomains(), mdg.num_subdomains()), dtype=sps.csc_array
    )
    for sd in mdg.subdomains():
        if sd.dim >= n_minus_k:
            # Get indice (node_numbers) in grid_bucket
            node_nr = mdg.subdomains().index(sd)
            # There are no tip cells, the other entities are tagged on the grid
            if n_minus_k == 0:
                is_tip = np.zeros(sd.num_cells, dtype=bool)
            else:
                is_tip = sd.tags["tip_" + get_codim_str(n_minus_k)]
            # Add the sparse matrix
            is_tip_dof[node_nr, node_nr] = sps.diags_array(
                np.logical_not(is_tip), dtype=int
            )

    pg.bmat.replace_nones_with_zeros(is_tip_dof)
    return is_tip_dof if as_bmat else sps.block_array(is_tip_dof).tocsc()


def remove_tip_dofs(mdg: pg.MixedDimensionalGrid, n_minus_k: int) -> sps.csc_array:
    """
    Compute the operator that removes the tip degrees of freedom.

    Args:
        mdg (pg.MixedDimensionalGrid): The mixed-dimensional grid.
        n_minus_k (int): The difference between the dimension and the order of the
            differential form.

    Returns:
        sps.csc_array: The operator that removes the tip degrees of freedom.
    """
    R = zero_tip_dofs(mdg, n_minus_k)
    R = cast(sps.sparray, R).tocsr()
    return R[R.indices, :].tocsc()


def get_codim_str(n_minus_k: int) -> str:
    """
    Helper function that returns the name of the mesh entity.

    Args:
        n_minus_k (int): The codimension of the mesh entity.

    Returns:
        str: The name of the mesh entity.
    """
    return ["cells", "faces", "ridges", "peaks"][n_minus_k]


def create_restriction(keep_dof: np.ndarray) -> sps.csc_array:
    """
    Helper function to create the restriction mapping.

    Args:
        keep_dof (np.ndarray): Boolean array indicating which degrees of freedom (dofs)
            to keep. True for the dofs of the system, False for the overwritten values.

    Returns:
        sps.csc_array: The restriction mapping matrix.
    """
    R = sps.diags_array(keep_dof, dtype=int).tocsr()
    return R[R.indices, :].tocsc()


def restrict_csc_array(
    A: sps.csc_array, rows: np.ndarray, cols: np.ndarray
) -> sps.csc_array:
    """
    Restricts a csc array to the specified rows and columns. The rows and cols are
    assumed to be boolean arrays.

    Args:
        A (sps.csc_array): The original operator array.
        rows (np.ndarray): Boolean mask selecting the row entities.
        cols (np.ndarray): Boolean mask selecting the column entities.

    Returns:
        sps.csc_array: The submatrix obtained by restricting to the specified rows and
        columns.
    """
    R_row = create_restriction(rows)
    R_col = create_restriction(cols)

    A_sub = R_row @ A @ R_col.T

    return A_sub.tocsc()
