"""Module for the discretizations of the vector L2 space."""

from __future__ import annotations

from typing import Callable, Type

import numpy as np
import porepy as pp
import scipy.sparse as sps

import pygeon as pg


class VecPwPolynomials(pg.VecDiscretization):
    """
    A class representing an abstract vector piecewise polynomial discretization.
    """

    poly_order: int
    """Polynomial degree of the basis functions"""

    tensor_order: int = pg.VECTOR
    """Vector-valued discretization"""

    base_discr: pg.PwPolynomials | pg.VecPwPolynomials

    def assemble_mass_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the mass matrix :math:`(K^{-1} u, v)_\Omega` using the
        scalar and tensor weights in data, where :math:`K^{-1}` is the
        second-order tensor and :math:`u, v` are in :class:`pg.VecPwPolynomials`
        (vector L2). Both domain and range lie in :class:`pg.VecPwPolynomials`.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Dictionary with physical parameters for scaling.

        Returns:
            sps.csc_array: The mass matrix.
        """
        return self._assemble_tensor_weighted_inner_product(
            sd, data, "assemble_mass_matrix"
        )

    def assemble_lumped_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the lumped mass matrix, which is an approximation by a quadrature rule
        of :math:`(K^{-1} u, v)_\Omega` for :class:`pg.VecPwPolynomials` (vector L2),
        using the scalar and tensor weights in data.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Dictionary with physical parameters for scaling.

        Returns:
            sps.csc_array: The lumped mass matrix.
        """
        return self._assemble_tensor_weighted_inner_product(
            sd, data, "assemble_lumped_matrix"
        )

    def _assemble_tensor_weighted_inner_product(
        self, sd: pg.Grid, data: dict | None, inner_product_method: str
    ) -> sps.csc_array:
        """
        Assemble an inner product weighted by a tensor, given in data.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Dictionary with physical parameters for scaling.
            inner_product_method (str): Assembly method of parent class for the inner
                product.

        Returns:
            sps.csc_array: The inner product matrix.
        """

        # Retrieve the block-diagonal mass or lumped matrix. This one is weighted with
        # the scalar pg.WEIGHT from the data, if provided.
        M = getattr(super(), inner_product_method)(sd, data)

        # Retrieve the second-order tensor from the data and assemble the weighting
        # matrix.
        sot = pg.get_cell_data(
            sd, data, self.keyword, pg.SECOND_ORDER_TENSOR, pg.MATRIX
        )
        W = self.assemble_weighting_matrix(sd, sot)

        # Since the basis functions are discontinuous, we can assemble the weights using
        # a matrix product.
        return M @ W

    def assemble_weighting_matrix(
        self, sd: pg.Grid, sot: pp.SecondOrderTensor
    ) -> sps.csc_array:
        """
        Assembles the weighting matrix :math:`K^{-1}` based on a second-order tensor.

        Args:
            sd (pg.Grid): The grid.
            sot (pp.SecondOrderTensor): The physical scaling parameter. Usually the
                inverse of the permeability.

        Returns:
            sps.csc_array: The weighting matrix.
        """
        # Rotate the tensor, of shape (3, 3, num_cells), to the plane or the line of
        # the grid: R K R^T on each cell, of shape (dim, dim, num_cells)
        R = sd.rotation_matrix
        rotated_sot = np.einsum("ai,ijc,bj->abc", R, sot.values, R)

        # Due to our dof numbering convention, we loop through the grid
        # once for each dof of a cell.
        tiled_sot = np.tile(rotated_sot, self.base_discr.ndof_per_element(sd.dim))

        # Create a block-array of diagonal matrices containing the tensor entries.
        bmat = [
            [sps.diags_array(tiled_sot[i, j, :]) for j in range(sd.dim)]
            for i in range(sd.dim)
        ]

        return sps.block_array(bmat).tocsc()

    def local_dofs_of_cell(self, sd: pg.Grid, c: int) -> np.ndarray:
        """
        Compute the local degrees of freedom (DOFs) indices for a cell, with the
        components in the plane or the line of the grid.

        Args:
            sd (pg.Grid): The grid.
            c (int): The index of the cell for which the local DOFs are to be computed.

        Returns:
            np.ndarray: An array containing the local DOFs of the specified cell,
            adjusted for the vector-valued nature of the discretization.
        """
        n_base = self.base_discr.ndof(sd)

        dof_base = self.base_discr.local_dofs_of_cell(sd, c)
        shift = np.repeat(n_base * np.arange(sd.dim), dof_base.size)

        dof_base = np.tile(dof_base, sd.dim)

        return dof_base + shift

    def get_range_discr_class(self, dim: int) -> Type[pg.Discretization]:
        """
        Returns the range discretization class for the given dimension.

        Args:
            dim (int): The dimension of the range space.

        Returns:
            Type[pg.Discretization]: The range discretization class.
        """
        return self.base_discr.get_range_discr_class(dim)

    def assemble_nat_bc(
        self,
        sd: pg.Grid,
        _func: Callable[[np.ndarray], np.ndarray],
        _b_faces: np.ndarray,
    ) -> np.ndarray:
        """
        Assembles the natural boundary condition vector, equal to zero.

        For vector-valued piecewise polynomials (vector L2), the natural boundary
        condition is zero since these are discontinuous functions with no boundary
        trace.

        Args:
            sd (pg.Grid): The grid.
            func (Callable[[np.ndarray], np.ndarray]): The function defining the
                 natural boundary condition.
            b_faces (np.ndarray): The boundary faces, as a boolean mask or as indices.

        Returns:
            np.ndarray: The assembled natural boundary condition vector.
        """
        return np.zeros(self.ndof(sd))

    def proj_to_higher_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        """
        Projects the discretization to +1 order discretization.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The projection matrix.
        """
        proj = self.base_discr.proj_to_higher_PwPolynomials(sd)
        return self.vectorize(sd.dim, proj)

    def proj_to_lower_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        """
        Projects the discretization to -1 order discretization.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The projection matrix.
        """
        proj = self.base_discr.proj_to_lower_PwPolynomials(sd)
        return self.vectorize(sd.dim, proj)

    def assemble_dot_product(
        self, sd: pg.Grid, vector_field: np.ndarray
    ) -> sps.csc_array:
        r"""
        Assembles the dot product :math:`\boldsymbol{u} \mapsto \boldsymbol{w} \cdot
        \boldsymbol{u}` with a vector field :math:`\boldsymbol{w}` constant on each
        cell, from the vector piecewise polynomials to the scalar ones of the same
        order. For the matrix-valued functions, see
        :meth:`pg.MatPwPolynomials.assemble_dot_product`.

        The field is given in the ambient coordinates and rotated to the plane of the
        grid with ``sd.rotation_matrix``, as the components of the vector piecewise
        polynomials. On each cell, its value multiplies all the degrees of freedom of
        each component, so that the matrix is

        .. math::

            \begin{bmatrix}
                \operatorname{diag}(w_1) & \cdots & \operatorname{diag}(w_d)
            \end{bmatrix},

        with the values of each component repeated on the degrees of freedom of each
        cell.

        Args:
            sd (pg.Grid): The grid.
            vector_field (np.ndarray): The vector field, of shape (3, num_cells).

        Returns:
            sps.csc_array: The dot product matrix.
        """
        w = sd.rotation_matrix @ vector_field
        num_dofs = self.base_discr.ndof_per_element(sd.dim)
        dot = [sps.diags_array(np.tile(w_a, num_dofs)) for w_a in w]

        return sps.csc_array(sps.hstack(dot))

    def assemble_broken_grad_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the broken (element-wise) gradient matrix for the given grid,
        computing :math:`\nabla_h u` element-wise for each vector component of
        :math:`u \in` :class:`pg.VecPwPolynomials`. The result lands in the
        corresponding matrix-valued piecewise polynomial space.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The assembled broken gradient matrix.
        """
        grad = self.base_discr.assemble_broken_grad_matrix(sd)
        return self.vectorize(sd.dim, grad)


class VecPwConstants(VecPwPolynomials):
    """
    A class representing the discretization using vector piecewise constant functions.
    """

    poly_order = 0
    """Polynomial degree of the basis functions"""

    dims = (1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def __init__(self, keyword: str = pg.UNITARY_DATA) -> None:
        """
        Initialize the vector discretization class.
        The base discretization class is pg.PwConstants.

        Args:
            keyword (str): The keyword for the vector discretization class.
                Defaults to pg.UNITARY_DATA.
        """
        super().__init__(keyword)
        self.base_discr = pg.PwConstants(keyword)


class VecPwLinears(VecPwPolynomials):
    """
    A class representing the discretization using vector piecewise linear functions.
    """

    poly_order = 1
    """Polynomial degree of the basis functions"""

    dims = (1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def __init__(self, keyword: str = pg.UNITARY_DATA) -> None:
        """
        Initialize the vector discretization class.
        The base discretization class is pg.PwLinears.

        Args:
            keyword (str): The keyword for the vector discretization class.
                Defaults to pg.UNITARY_DATA.
        """
        super().__init__(keyword)
        self.base_discr = pg.PwLinears(keyword)


class VecPwQuadratics(VecPwPolynomials):
    """
    A class representing the discretization using vector piecewise quadratic functions.
    """

    poly_order = 2
    """Polynomial degree of the basis functions"""

    dims = (1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def __init__(self, keyword: str = pg.UNITARY_DATA) -> None:
        """
        Initialize the vector discretization class.
        The base discretization class is pg.PwQuadratics.

        Args:
            keyword (str): The keyword for the vector discretization class.
                Defaults to pg.UNITARY_DATA.
        """
        super().__init__(keyword)
        self.base_discr = pg.PwQuadratics(keyword)
