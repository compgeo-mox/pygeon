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

    def assemble_stiff_matrix_elasticity(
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
        # The stabilization is scaled with 2 mu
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
