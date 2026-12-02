"""Module for the virtual element discretizations of the vector H1 space."""

from typing import Type

import numpy as np
import scipy.sparse as sps

import pygeon as pg


class VecVLagrange1(pg.VDiscretization, pg.VecLagrange1):
    r"""
    Vector-value Lagrange virtual element discretization that conforms to H1.

    Convention for the ordering is first all the x then all the y.

    The stress tensor and strain tensor are represented as vectors unrolled row-wise.
    In 2D, the stress tensor has a length of 4.

    We are considering the following structure of the stress tensor in 2D:

    .. math::

        \sigma = \begin{bmatrix}
            \sigma_{xx} & \sigma_{xy} \\
            \sigma_{yx} & \sigma_{yy}
        \end{bmatrix}

    which is represented in the code unrolled row-wise as a vector of length 4:

    .. math::

        \sigma = [\sigma_{xx}, \sigma_{xy}, \sigma_{yx}, \sigma_{yy}]

    The strain tensor follows the same approach.
    """

    base_discr: pg.VLagrange1

    def assemble_penalisation_matrix(
        self, sd: pg.Grid, _data: dict | None = None
    ) -> sps.csc_array:
        """
        Assembles and returns the VEM penalisation matrix, which stabilizes the virtual
        element method by penalizing the non-polynomial part of the solution.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional data for the assembly process.

        Returns:
            sps.csc_array: The penalisation matrix obtained from the discretization.
        """
        # Precomputations
        cell_nodes = sd.cell_nodes()
        cell_diams = sd.cell_diameters()

        # Data allocation
        size = np.sum(np.square(cell_nodes.sum(0)))
        rows_I = np.empty(size, dtype=int)
        cols_J = np.empty(size, dtype=int)
        data_V = np.empty(size)
        idx = 0

        for cell, diam in enumerate(cell_diams):
            loc = slice(cell_nodes.indptr[cell], cell_nodes.indptr[cell + 1])
            nodes_loc = cell_nodes.indices[loc]

            A = self.assemble_loc_penalisation_matrix(sd, cell, diam, nodes_loc)

            # Save values for local mass matrix in the global structure
            cols = np.tile(nodes_loc, (nodes_loc.size, 1))
            loc_idx = slice(idx, idx + cols.size)
            rows_I[loc_idx] = cols.T.ravel()
            cols_J[loc_idx] = cols.ravel()
            data_V[loc_idx] = A.ravel()
            idx += cols.size

        scalar_pen = sps.csc_array((data_V, (rows_I, cols_J)))
        return sps.kron(sps.eye_array(sd.dim), scalar_pen).tocsc()

    def assemble_loc_penalisation_matrix(
        self, sd: pg.Grid, cell: int, diam: float, nodes: np.ndarray
    ) -> np.ndarray:
        r"""
        Computes the local VEM penalisation matrix
        :math:`((I - \Pi) u, (I - \Pi) v)` on a given cell, in the degrees of freedom,
        stabilizing the non-polynomial part. Based on the Hitchhiker's (6.5).

        Args:
            sd (pg.Grid): The grid.
            cell (int): The index of the cell on which to compute the matrix.
            diam (float): The diameter of the cell.
            nodes (np.ndarray): The array of nodes associated with the cell.

        Returns:
            np.ndarray: The computed local VEM penalisation matrix.
        """
        proj = self.base_discr.assemble_loc_proj_to_mon(sd, cell, diam, nodes)

        D = self.base_discr.assemble_loc_dofs_of_monomials(sd, cell, diam, nodes)
        I_minus_Pi = np.eye(nodes.size) - D @ proj

        return I_minus_Pi.T @ I_minus_Pi

    def assemble_stiff_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the VEM linear elasticity stiffness matrix

        .. math::

            2\mu (\varepsilon(u), \varepsilon(v))_\Omega
            + \lambda (\nabla \cdot u, \nabla \cdot v)_\Omega

        where :math:`\mu` and :math:`\lambda` are the Lamé parameters, plus a VEM
        penalisation term.

        Args:
            sd (pg.Grid): The grid on which the finite element method is defined.
            data (dict | None): Additional data required for the assembly process.

        Returns:
            sps.csc_array: The assembled global stiffness matrix.
        """
        # compute the two parts of the global stiffness matrix
        sym_sym = self.assemble_symgrad_symgrad_matrix(sd, data)
        div_div = self.assemble_div_div_matrix(sd, data)

        # penalisation
        dofi_dofi = self.assemble_penalisation_matrix(sd)

        # return the global stiffness matrix
        return sym_sym + div_div + dofi_dofi

    def get_range_discr_class(self, dim: int) -> Type[pg.Discretization]:
        """
        Returns the range discretization class for the given dimension.

        Args:
            dim (int): The dimension of the range space.

        Raises:
            NotImplementedError: There is no range discretization for the vector
                Lagrangian 1 in PyGeoN.
        """
        raise NotImplementedError(
            "There's no range discr for the vector VLagrangian 1 in PyGeoN"
        )

    def compute_stress(
        self,
        sd: pg.Grid,
        u: np.ndarray,
        data: dict,
    ) -> np.ndarray:
        """
        Compute the stress tensor for a given displacement field at the cell centers,
        as a (num_cells, dim, dim) array.

        Args:
            sd (pg.Grid): The grid.
            u (np.ndarray): The displacement field.
            data (dict): Data for the computation including the Lamé parameters accessed
                with the keys pg.LAME_LAMBDA and pg.LAME_MU.
                Both float and np.ndarray are accepted.

        Returns:
            np.ndarray: The stress tensor.
        """
        # construct the differentials
        symgrad = self.assemble_symgrad_matrix(sd)
        div = self.assemble_div_matrix(sd)

        p0 = pg.PwConstants(self.keyword)
        proj = p0.eval_at_cell_centers(sd)

        # retrieve Lamé parameters
        mu = pg.get_cell_data(sd, data, self.keyword, pg.LAME_MU)
        mu = np.tile(mu, np.square(sd.dim))
        lambda_ = pg.get_cell_data(sd, data, self.keyword, pg.LAME_LAMBDA)

        # compute the two terms and split on each component
        sigma = np.array(np.split(2 * mu * (symgrad @ u), np.square(sd.dim)))
        sigma[:: (sd.dim + 1)] += lambda_ * (div @ u)

        # compute the actual dofs
        sigma = sigma @ proj

        # create the indices to re-arrange the components for the second
        # order tensor
        idx = np.arange(np.square(sd.dim)).reshape((sd.dim, -1), order="F")

        return sigma[idx].T
