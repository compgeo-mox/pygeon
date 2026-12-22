"""Module for base finite volume discretization classes."""

import abc
import warnings
from typing import Type

import numpy as np
import porepy as pp
import scipy.sparse as sps

import pygeon as pg


class FiniteVolumeDiscretization(abc.ABC):
    """
    Abstract class for PyGeoN finite volume discretization methods.
    """

    defined_on_dim: np.ndarray
    """Whether the discretization is defined on the grids of dimension 0, 1, 2 and 3"""

    def __init__(self, keyword: str = pg.UNITARY_DATA) -> None:
        """
        Initialize the FiniteVolumeDiscretization object.

        Args:
            keyword (str): The keyword used to identify the discretization method.
                Defaults to pg.UNITARY_DATA.
        """
        self.keyword = keyword
        self.bc_type: Type[pg.FiniteVolumeBC]

    def ndof(self, sd: pg.Grid) -> int:
        """
        Returns the number of degrees of freedom on a given grid.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            int: The number of degrees of freedom.
        """
        return self.ndof_per_element(sd.dim) * sd.num_cells

    def assemble_system_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assemble the system matrix, given by

        .. math::

            S_0 \partial_t p + \nabla \cdot (K_{\text{eff}} \cdot)

        where :math:`S_0` is the storativity and :math:`K_{\text{eff}}` is the effective
        conductivity from :meth:`pg.FiniteVolumeDiscretization.assemble_dual_var_map`,
        using the material parameters in the data dictionary.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): The data dictionary.

        Returns:
            sps.csc_array: The discretization matrix.
        """
        # Assemble the zero'th order accumulation terms
        M = self.assemble_accumulation_terms(sd, data)

        # Assemble the second order terms, given by div(dual variables)
        A = self.div(sd) @ self.assemble_dual_var_map(sd, data)

        # Assemble the matrix
        return (M + A).tocsc()

    def div(self, sd: pg.Grid) -> sps.csc_array:
        """
        Assembles the block-diagonal divergence operator acting on all the face-based
        dual variables.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The divergence operator.
        """
        return sps.kron(
            sps.eye_array(self.ndof_per_element(sd.dim)), pg.div(sd), format="csc"
        )

    def face_area_scaling(self, sd: pg.Grid) -> np.ndarray:
        """
        Assembles the scaling vector with the face areas, for the face-based dual
        variables.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            np.ndarray: The scaling vector.
        """
        return np.tile(sd.face_areas, self.ndof_per_element(sd.dim))

    def check_nonnegative_weights(self, weight: np.ndarray) -> None:
        """
        Check whether all weighted distances are nonnegative.

        Args:
            weight (np.ndarray): The physical parameter weights.
        """
        if np.any(weight < 0):
            warnings.warn(
                f"There are {(weight < 0).sum()} extra-cellular cell centers."
            )

    def compute_harmonic_avg(self, faces: np.ndarray, dists: np.ndarray) -> np.ndarray:
        r"""
        Compute the harmonic average

        .. math::

            \left(
                \frac{\delta_i}{\kappa_i} + \frac{\delta_j}{\kappa_j}
            \right)^{-1}

        at each face, between cells :math:`i` and :math:`j`, with
        :math:`\delta / \kappa` the weighted distances. This is used to compute the
        effective permeability at the face.

        Args:
            faces (np.ndarray): The extended array of faces.
            dists (np.ndarray): The extended array of weighted distances.

        Returns:
            np.ndarray: The face-wise harmonic averages.
        """
        return np.array(1 / np.bincount(faces, weights=dists))

    def get_bcs_from_data(self, sd: pg.Grid, data: dict | None) -> pg.FiniteVolumeBC:
        """
        Extracts the FiniteVolumeBC object from the data dictionary, if it exists.
        Else, it creates a new one and inserts it in data.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): The data dictionary.

        Returns:
            pg.FiniteVolumeBC: The boundary condition object.
        """
        if not data:
            data = pp.initialize_data({}, self.keyword)

        if "bc" in data[pp.PARAMETERS][self.keyword]:
            bcs = data[pp.PARAMETERS][self.keyword]["bc"]
        else:
            bcs = self.bc_type(sd, data, self.keyword)
        return bcs

    def assemble_rhs_boundary_vector(
        self, sd: pg.Grid, data: dict | None = None
    ) -> np.ndarray:
        r"""
        Assembles the right-hand side vector related to the boundary conditions. The
        boundary conditions are encoded by taking the divergence of the dual variable
        and negating it, because it was moved to the rhs.

        .. math::

            -\nabla \cdot (A_{\text{bdry}} g)

        where :math:`g` contains boundary dual and primary variable values.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): The data dictionary.

        Returns:
            np.ndarray: The right-hand side vector.
        """
        dual_var = self.bdry_contribution_dual_variable(sd, data)

        return -self.div(sd) @ dual_var

    def bdry_contribution_dual_variable(
        self, sd: pg.Grid, data: dict | None
    ) -> np.ndarray:
        r"""
        Assembles the contributions of the boundary conditions on the dual variable.

        .. math::

            q_{\text{bdry}} = A_{\text{bdry}} g

        where :math:`g` contains boundary dual and primary variable values.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): The data dictionary.

        Returns:
            np.ndarray: The contribution of the boundary conditions to the dual
            variable on the faces.
        """
        A_rhs = self.assemble_bdry_dual_var_map(sd, data)

        bcs = self.get_bcs_from_data(sd, data)
        dual = bcs.dual_var / sd.face_areas
        prim = bcs.primary_var

        g = np.hstack((dual.ravel(), prim.ravel()))

        return A_rhs @ g

    def ndof_per_element(self, dim: int) -> int:
        """
        Returns the number of degrees of freedom of a single element, obtained by
        summing the dofs per entity.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            int: The number of degrees of freedom per element.
        """
        return self.ndof_per_entity(dim).sum()

    def postprocess_dual_variable(
        self, primary_var: np.ndarray, sd: pg.Grid, data: dict | None
    ) -> np.ndarray:
        r"""
        Assembles the dual variable on the grid faces based on the primary variable and
        the boundary conditions.

        Args:
            primary_var (np.ndarray): The degrees of freedom of the primary variable.
            sd (pg.Grid): The grid.
            data (dict | None): The data dictionary.

        Returns:
            np.ndarray: The dual variable on the faces.
        """
        dual_var = self.assemble_dual_var_map(sd, data) @ primary_var
        dual_var += self.bdry_contribution_dual_variable(sd, data)

        return dual_var

    @abc.abstractmethod
    def ndof_per_entity(self, dim: int) -> np.ndarray:
        """
        Returns the number of degrees of freedom associated to a single geometric
        entity, ordered by the dimension of the entity as [0, 1, 2, 3].

        Args:
            dim (int): The dimension of the grid.

        Returns:
            np.ndarray: The number of degrees of freedom per entity, of size 4.
        """

    @abc.abstractmethod
    def assemble_dual_var_map(self, sd: pg.Grid, data: dict | None) -> sps.csc_array:
        r"""
        Assembles the mapping from cell-based primary variables to face-based dual
        variables. In the TPFA case, this maps cell pressures :math:`p` to face
        fluxes :math:`q = |F| K_{\text{eff}} (p_i - p_j)`.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): The data dictionary.

        Returns:
            sps.csc_array: The matrix mapping primary to dual variables.
        """

    @abc.abstractmethod
    def assemble_accumulation_terms(
        self, sd: pg.Grid, data: dict | None
    ) -> sps.csc_array:
        r"""
        Assemble the zeroth-order (accumulation) terms for the primary variables,
        typically a diagonal mass matrix representing :math:`S_0 \partial_t p` where
        :math:`S_0` is the storativity coefficient.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): The data dictionary.

        Returns:
            sps.csc_array: The diagonal mass matrix.
        """

    @abc.abstractmethod
    def assemble_bdry_dual_var_map(
        self, sd: pg.Grid, data: dict | None
    ) -> sps.csc_array:
        """
        Assembles the matrix that maps from the boundary condition values to the dual
        variables on the boundary faces, encoding Dirichlet and Neumann BCs in the
        flux computation.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): The data dictionary.

        Returns:
            sps.csc_array: The matrix to be multiplied with the boundary data g.
        """
