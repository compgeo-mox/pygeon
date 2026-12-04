"""Module for the virtual element discretizations of the vector H1 space."""

from typing import Type

import numpy as np
import scipy.sparse as sps

import pygeon as pg


class VecVLagrange1(pg.VDiscretization, pg.VecLagrange1):
    """
    Vector-valued Lagrange virtual element discretization that conforms to H1, with
    each component in :class:`pg.VLagrange1`.

    Convention for the ordering is first all the x, then all the y (then all the z).
    """

    base_discr: pg.VLagrange1

    dims = (1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def __init__(self, keyword: str = pg.UNITARY_DATA) -> None:
        """
        Initialize the vector discretization class.
        The base discretization class is pg.VLagrange1.

        Args:
            keyword (str): The keyword for the vector discretization class.
                Defaults to pg.UNITARY_DATA.
        """
        super().__init__(keyword)
        self.base_discr = pg.VLagrange1(keyword)

    def assemble_stabilization(
        self, sd: pg.Grid, cell_weights: np.ndarray
    ) -> sps.csc_array:
        """
        Returns the stabilization term of :meth:`pg.VLagrange1.assemble_stabilization`,
        applied to each component of the vector field.

        Args:
            sd (pg.Grid): The grid.
            cell_weights (np.ndarray): The scaling of the stabilization on each cell.

        Returns:
            sps.csc_array: The stabilization matrix.
        """
        S = self.base_discr.assemble_stabilization(sd, cell_weights)
        return self.vectorize(sd.dim, S)

    def assemble_lumped_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        """
        Returns the lumped mass matrix of :meth:`pg.VLagrange1.assemble_lumped_matrix`,
        applied to each component of the vector field.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional data for the assembly process.

        Returns:
            sps.csc_array: The diagonal lumped mass matrix.
        """
        M = self.base_discr.assemble_lumped_matrix(sd, data)
        return self.vectorize(sd.dim, M)

    def assemble_stiff_matrix_elasticity(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the VEM linear elasticity stiffness matrix

        .. math::

            2\mu (\varepsilon(u), \varepsilon(v))_\Omega
            + \lambda (\nabla \cdot u, \nabla \cdot v)_\Omega

        where :math:`\mu` and :math:`\lambda` are the Lamé parameters, plus the
        stabilization of :meth:`pg.VecVLagrange1.assemble_stabilization`, scaled on each
        cell with :math:`2 \mu h^{d - 2}`, with :math:`h` the cell diameter and
        :math:`d` the dimension of the grid.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): The data with the Lamé parameters, accessed with the
                keys pg.LAME_MU and pg.LAME_LAMBDA.

        Returns:
            sps.csc_array: The assembled global stiffness matrix.
        """
        mu = pg.get_cell_data(sd, data, self.keyword, pg.LAME_MU)
        cell_weights = 2 * mu * sd.cell_diameters() ** (sd.dim - 2)

        A = super().assemble_stiff_matrix_elasticity(sd, data)
        A += self.assemble_stabilization(sd, cell_weights)

        return A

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
