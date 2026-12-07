"""Module for the vector discretization class."""

from typing import Callable, cast

import numpy as np
import scipy.sparse as sps

import pygeon as pg


class VecDiscretization(pg.Discretization):
    """
    A class representing a vectorized discretization for a given base discretization.
    The base needs to be specified in the __init__ function.

    The functions and the data are given in the ambient coordinates, with 3
    components, while the degrees of freedom of the components are in the plane or
    the line of the grid, given by ``sd.rotation_matrix``: the interpolation and the
    natural boundary conditions rotate the functions to the grid, and the evaluation
    at the cell centers rotates the result back to the ambient coordinates.
    """

    base_discr: pg.Discretization
    """The scalar discretization method."""

    def ndof_per_entity(self, dim: int) -> np.ndarray:
        """
        Returns the number of degrees of freedom per geometric entity, ordered by
        the dimension of the entity as [0, 1, 2, 3].
        In this case, the degrees of freedom of the base discretization,
        repeated dim times.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            np.ndarray: The number of degrees of freedom per entity.
        """
        return self.base_discr.ndof_per_entity(dim) * dim

    def assemble_mass_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles and returns the mass matrix.

        For a vector discretization space :math:`V_h^d` (with :math:`d` the
        space dimension), the matrix represents the block-diagonal bilinear form

        .. math::

            (u, v)_\Omega, \quad u, v \in V_h^d,

        for each vector component independently, optionally weighted by physical
        parameters. Both domain and range lie in :math:`V_h^d`.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional data for the assembly.

        Returns:
            sps.csc_array: The mass matrix obtained from the discretization.
        """
        mass = self.base_discr.assemble_mass_matrix(sd, data)
        return self.vectorize(sd.dim, mass)

    def assemble_diff_matrix(self, sd: pg.Grid) -> sps.csc_array:
        """
        Assembles the matrix corresponding to the differential operator.

        The matrix :math:`D` is the block-diagonal version of the scalar
        differential operator (from :attr:`pg.VecDiscretization.base_discr`), applied
        component-wise from :math:`V_h^d` to its range space :math:`W_h^d`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The differential matrix.
        """
        diff = self.base_discr.assemble_diff_matrix(sd)
        return self.vectorize(sd.dim, diff)

    def assemble_stiff_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        """
        Assembles the stiffness matrix, given by :math:`B^T A B` applied
        block-diagonally to each vector component, where :math:`B` is the
        differential matrix (from :math:`V_h^d` to :math:`W_h^d`) and
        :math:`A` is the range mass matrix of :math:`W_h^d`.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Dictionary with physical parameters for scaling.

        Returns:
            sps.csc_array: The stiffness matrix.
        """
        diff = self.base_discr.assemble_stiff_matrix(sd, data)
        return self.vectorize(sd.dim, diff)

    def assemble_lumped_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the lumped mass matrix given by the row sums on the diagonal.

        The lumped matrix is a diagonal approximation of the block-diagonal mass matrix
        :math:`(u, v)_\Omega,\ u, v \in V_h^d`, computed component-wise from the scalar
        base discretization (:attr:`pg.VecDiscretization.base_discr`).

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Dictionary with physical parameters for scaling.

        Returns:
            sps.csc_array: The lumped mass matrix.
        """
        lumped_mass = self.base_discr.assemble_lumped_matrix(sd, data)
        return self.vectorize(sd.dim, lumped_mass)

    def proj_to_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        """
        Construct the matrix for projecting a vector function to a piecewise
        vector space.

        Args:
            sd (pg.Grid): The grid on which to construct the matrix.

        Returns:
            sps.csc_array: The matrix representing the projection.
        """
        proj = self.base_discr.proj_to_PwPolynomials(sd)
        return self.vectorize(sd.dim, proj)

    def interpolate(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Interpolates a function onto the finite element space, component-wise with
        the base discretization. The function is given in the ambient coordinates, and
        its components are rotated to the plane or the line of the grid with
        ``sd.rotation_matrix``, as the degrees of freedom.

        Args:
            sd (pg.Grid): The grid.
            func (Callable): A function that returns the function values at coordinates,
                with a first axis of size 3.

        Returns:
            np.ndarray: The values of the degrees of freedom.
        """
        # The component d in the plane of the grid is the product of the row d of the
        # rotation with the first axis of the values: their rows for the matrix spaces,
        # of shape (3, 3, num_points), which R[d] @ would contract with the columns
        R = sd.rotation_matrix
        interp = [
            self.base_discr.interpolate(sd, lambda x: np.tensordot(R[d], func(x), 1))
            for d in np.arange(sd.dim)
        ]
        return np.hstack(interp)

    def eval_at_cell_centers(self, sd: pg.Grid) -> sps.csc_array:
        """
        Assembles the matrix for evaluating the discretization at the cell centers,
        component-wise with the base discretization. The components are rotated back
        from the plane or the line of the grid to the ambient coordinates with
        ``sd.rotation_matrix``.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The evaluation matrix.
        """
        if self.ndof(sd) == 0:
            return sps.csc_array((pg.AMBIENT_DIM**self.tensor_order, 0))

        P = self.vectorize(sd.dim, self.base_discr.eval_at_cell_centers(sd))
        R = sps.kron(sd.rotation_matrix.T, sps.eye_array(P.shape[0] // sd.dim))

        return sps.csc_array(R @ P)

    def assemble_nat_bc(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray], b_faces: np.ndarray
    ) -> np.ndarray:
        r"""
        Assembles the natural boundary condition vector component-wise: the natural
        condition of the scalar base discretization
        (:attr:`pg.VecDiscretization.base_discr`) for each component of the vector datum
        :math:`\boldsymbol{g}`. This is
        :math:`(\boldsymbol{v}, \boldsymbol{g})_{\partial\Omega}` for the vector
        Lagrange spaces and
        :math:`(\boldsymbol{\tau} \boldsymbol{n}, \boldsymbol{g})_{\partial\Omega}` for
        the vector H(div) spaces, with one row of :math:`\boldsymbol{\tau}` per
        component. The result is a vector in the dual of :math:`V_h^d`.

        Args:
            sd (pg.Grid): The grid.
            func (Callable[[np.ndarray], np.ndarray]): The vector function defining
                 the natural boundary condition, in the ambient coordinates.
            b_faces (np.ndarray): The boundary faces, as a boolean mask or as indices.

        Returns:
            np.ndarray: The assembled natural boundary condition vector.
        """
        # The component d in the plane of the grid, as in interpolate
        R = sd.rotation_matrix
        nat_bc = [
            self.base_discr.assemble_nat_bc(
                sd, lambda x: np.tensordot(R[d], func(x), 1), b_faces
            )
            for d in np.arange(sd.dim)
        ]
        return np.hstack(nat_bc)

    def assemble_broken_div_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the broken, element-wise divergence operator.
        This operator is only implemented for vector-valued functions.

        The broken divergence :math:`\nabla_h \cdot` acts element-wise on functions in
        the vector finite element space :math:`V_h^d`, mapping to the scalar piecewise
        polynomial space. See :attr:`pg.VecDiscretization.base_discr` for the underlying
        scalar space.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The divergence matrix.

        Raises:
            NotImplementedError: If the discretization is not vector-valued.
        """
        if self.tensor_order != pg.VECTOR:
            raise NotImplementedError(
                f"The broken divergence is only implemented for vector-valued "
                f"discretizations, while {type(self).__name__} has tensor order "
                f"{self.tensor_order}."
            )

        grad = self.assemble_broken_grad_matrix(sd)
        grad_space = cast(
            pg.MatPwPolynomials, self.get_broken_grad_discr()(self.keyword)
        )
        trace = grad_space.assemble_trace_matrix(sd)

        return trace @ grad

    def assemble_broken_curl_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the broken, element-wise curl operator.
        This operator is only implemented for vector-valued functions.

        The broken curl :math:`\nabla_h \times` acts element-wise on functions in the
        vector finite element space :math:`V_h^d`, as the asymmetry operator of
        :meth:`pg.MatPwPolynomials.assemble_asym_matrix` applied to the broken gradient:
        a scalar in 2D and a vector in 3D. See :attr:`pg.VecDiscretization.base_discr`
        for the underlying scalar space.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The curl matrix.

        Raises:
            NotImplementedError: If the discretization is not vector-valued.
        """
        if self.tensor_order != pg.VECTOR:
            raise NotImplementedError(
                f"The broken curl is only implemented for vector-valued "
                f"discretizations, while {type(self).__name__} has tensor order "
                f"{self.tensor_order}."
            )

        grad = self.assemble_broken_grad_matrix(sd)
        grad_space = cast(
            pg.MatPwPolynomials, self.get_broken_grad_discr()(self.keyword)
        )
        asym = grad_space.assemble_asym_matrix(sd)

        return asym @ grad

    def vectorize(self, dim: int, matrix: sps.csc_array) -> sps.csc_array:
        """
        Vectorizes the given matrix by repeating it for each dimension of the grid.

        Args:
            dim (int): Number of vector components.
            matrix (sps.csc_array): The matrix to be vectorized.

        Returns:
            sps.csc_array: The vectorized matrix.
        """
        return sps.kron(sps.eye_array(dim), matrix).tocsc()
