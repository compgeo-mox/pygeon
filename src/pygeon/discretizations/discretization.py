"""Module for the discretization class."""

from __future__ import annotations

import abc
from math import comb
from typing import Callable, Tuple, Type, cast

import numpy as np
import scipy.sparse as sps

import pygeon as pg


class Discretization(abc.ABC):
    """
    Abstract class for PyGeoN discretization methods.
    """

    poly_order: int
    """Polynomial degree of the basis functions"""

    tensor_order: int
    """Tensor order of the basis functions"""

    defined_on_dim: np.ndarray = np.array([False, True, True, True])
    """
    Whether the discretization is defined on the grids of dimension 0, 1, 2 and 3, for
    its dofs, mass and differential matrices, interpolation and evaluation at the cell
    centers. Some methods may support fewer dimensions.
    """

    def __init__(self, keyword: str = pg.UNITARY_DATA) -> None:
        """
        Initialize the Discretization object.

        Args:
            keyword (str): The keyword used to identify the discretization method.
                Defaults to pg.UNITARY_DATA.
        """
        self.keyword = keyword

    def __repr__(self) -> str:
        """
        Return a string representation of the Discretization object.

        The string includes the type of the discretization and, if available,
        the keyword associated with it.

        Returns:
            str: A string representation of the Discretization object.
        """
        s = f"Discretization of type {self.__class__.__name__}"
        if hasattr(self, "keyword"):
            s += f" with keyword {self.keyword}"
        return s

    def ndof(self, sd: pg.Grid) -> int:
        """
        Returns the number of degrees of freedom associated to the method, given by
        the dofs per entity contracted with the number of entities of the grid.

        Spaces whose dofs are not shared between neighboring elements, such as the
        discontinuous ones, override this method.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            int: The number of degrees of freedom.
        """
        return int(self.ndof_per_entity(sd.dim) @ sd.num_entities())

    @abc.abstractmethod
    def ndof_per_entity(self, dim: int) -> np.ndarray:
        """
        Returns the number of degrees of freedom of a single element, ordered by
        the dimension of the entity they are associated with as [0, 1, 2, 3].

        The entries count all the dofs of the element that lie on entities of a
        given dimension, so that their sum is the number of dofs per element. The
        implementations assume a simplicial element.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            np.ndarray: The number of degrees of freedom per entity, of size 4.
        """

    def ndof_per_element(self, dim: int) -> int:
        """
        Returns the number of degrees of freedom of a single element, obtained by
        contracting the dofs per entity with the number of entities of a simplex
        of dimension dim.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            int: The number of degrees of freedom per element.
        """
        num_entities = np.array([comb(dim + 1, k + 1) for k in range(4)])
        return int(self.ndof_per_entity(dim) @ num_entities)

    def get_PwPolynomials(
        self, poly_order: int, tensor_order: int
    ) -> Type[pg.PwPolynomials] | Type[pg.VecPwPolynomials]:
        """
        Returns the piecewise polynomial discretization class based on the polynomial
        order and the tensor order. This is a shallow wrapper that is meant to be
        overwritten in the Virtual Discretization child class.

        Args:
            poly_order (int): The polynomial order.
            tensor_order (int): The tensor order.

        Returns:
            Type[pg.PwPolynomials] | Type[pg.VecPwPolynomials]: The corresponding
            piecewise polynomial discretization class.
        """
        return pg.get_PwPolynomials(poly_order, tensor_order)

    def assemble_mass_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the mass matrix by projecting to the corresponding piecewise
        polynomial space.

        For a discretization space :math:`V_h`, the matrix represents the
        bilinear form

        .. math::

            (u, v)_\Omega, \quad u, v \in V_h,

        optionally weighted by physical parameters in ``data``. Both the domain
        and the range of this operator lie in :math:`V_h`.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Dictionary with physical parameters for scaling.

        Returns:
            sps.csc_array: The mass matrix.
        """
        return self._assemble_inner_product(sd, data, "assemble_mass_matrix")

    def assemble_lumped_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the lumped mass matrix using the corresponding piecewise polynomial
        space.

        For a discretization space :math:`V_h`, the lumped matrix approximates the mass
        matrix :math:`(u, v)_\Omega,\ u, v \in V_h` with the lumped matrix of the
        piecewise polynomials, obtained with a quadrature rule, transferred to
        :math:`V_h` through :meth:`pg.Discretization.proj_to_PwPolynomials`. Both the
        domain and the range lie in :math:`V_h`.

        The round-off entries of the product with the projection are removed, see
        :func:`pg.drop_small_entries`, so that the block structure of the
        lumped matrix is preserved.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Dictionary with physical parameters for scaling.

        Returns:
            sps.csc_array: The lumped mass matrix.
        """
        lumped = self._assemble_inner_product(sd, data, "assemble_lumped_matrix")
        return pg.drop_small_entries(lumped)

    def _assemble_inner_product(
        self, sd: pg.Grid, data: dict | None, pwp_method: str
    ) -> sps.csc_array:
        """
        General function to assemble an inner product matrix using the piecewise
        polynomial space.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Dictionary with physical parameters for scaling.
            pwp_method (str): Assembly method of the piecewise polynomial space.

        Returns:
            sps.csc_array: The inner product matrix.
        """
        # If there are no degrees of freedom, we return an empty matrix.
        if self.ndof(sd) == 0:
            return sps.csc_array((0, 0))

        # We project to the piecewise polynomials and use that mass matrix.
        Pi = self.proj_to_PwPolynomials(sd)
        pwp = self.get_PwPolynomials(self.poly_order, self.tensor_order)(self.keyword)
        M = getattr(pwp, pwp_method)(sd, data)

        return (Pi.T @ M @ Pi).tocsc()

    @abc.abstractmethod
    def assemble_diff_matrix(self, sd: pg.Grid) -> sps.csc_array:
        """
        Assembles the matrix corresponding to the differential operator.

        The matrix :math:`D` represents the discrete exterior derivative,
        mapping from the current finite element space :math:`V_h` to its range
        space :math:`W_h` (returned by :meth:`pg.Discretization.get_range_discr_class`).

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The differential matrix.
        """

    def assemble_stiff_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        """
        Assembles the stiffness matrix, which is given by :math:`B^T A B`,
        where :math:`B` is the differential matrix (from the current space
        :math:`V_h` to its range space :math:`W_h`) and :math:`A` is the
        mass matrix of the range discretization :math:`W_h`.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional data dictionary. Defaults to None.

        Returns:
            sps.csc_array: The stiffness matrix.
        """
        B = self.assemble_diff_matrix(sd)

        discr = self.get_range_discr_class(sd.dim)(self.keyword)
        A = discr.assemble_mass_matrix(sd, data)

        return (B.T @ A @ B).tocsc()

    @abc.abstractmethod
    def interpolate(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Interpolates a function onto the finite element space.

        Args:
            sd (pg.Grid): The grid.
            func (Callable): A function that returns the function values at coordinates.

        Returns:
            np.ndarray: The values of the degrees of freedom.
        """

    def eval_func_at_coords(
        self,
        func: Callable[[np.ndarray], np.ndarray],
        coords: np.ndarray,
        tensor_order: int | None = None,
    ) -> np.ndarray:
        """
        Evaluates a function at given coordinates. We assume that func(x) evaluates
        the given function for all coordinates in the columns of x at once; constant
        functions are broadcast to all the coordinates. The values are those of a
        scalar, a vector with 3 components or a 3 x 3 matrix, according to their tensor
        order, so that a constant vector is not mistaken for the values of a scalar
        function at 3 points.

        Args:
            func (Callable): A function that returns the function values at coordinates.
            coords (np.ndarray): A coordinate array with shape (3, n).
            tensor_order (int | None): The tensor order of the values of the function.
                Defaults to the tensor order of the discretization.

        Returns:
            np.ndarray: The values of the function, with the points along the last
            axis.

        Raises:
            RuntimeError: If the function is neither vectorized nor constant.
        """
        interp = np.asarray(func(coords))
        if tensor_order is None:
            tensor_order = self.tensor_order
        value_shape = (pg.AMBIENT_DIM,) * tensor_order
        num_pts = coords.shape[1]

        # A vectorized function gives the values with the points along the last axis
        if interp.shape == value_shape + (num_pts,):
            return interp

        # A constant function, e.g. lambda _: 1 or lambda _: np.array([1, 0, 0]), is
        # repeated at each point
        if interp.shape == value_shape:
            return np.tile(interp.reshape(value_shape + (1,)), num_pts)

        raise RuntimeError(
            f"The function evaluated at {num_pts} points gives values of shape "
            f"{interp.shape}, while {value_shape + (num_pts,)} or, for a constant "
            f"function, {value_shape} is expected: vectorize the function so that it "
            f"can be evaluated for multiple columns of the input array."
        )

    def eval_at_cell_centers(self, sd: pg.Grid) -> sps.csc_array:
        """
        Assembles the matrix for evaluating the discretization at the cell centers.

        The round-off entries of the product with the projection are removed, see
        :func:`pg.drop_small_entries`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The evaluation matrix.
        """
        # If there are no degrees of freedom, we return an empty matrix.
        if self.ndof(sd) == 0:
            return sps.csc_array((pg.AMBIENT_DIM**self.tensor_order, 0))

        Pi = self.proj_to_PwPolynomials(sd)
        Poly_space = self.get_PwPolynomials(self.poly_order, self.tensor_order)(
            self.keyword
        )

        return pg.drop_small_entries(Poly_space.eval_at_cell_centers(sd) @ Pi)

    def source_term(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Assembles the source term by interpolating the given function
        and multiplying by the mass matrix.

        Args:
            sd (pg.Grid): The grid.
            func (Callable): A function that returns the function values at coordinates.

        Returns:
            np.ndarray: The source term.
        """
        return self.assemble_mass_matrix(sd) @ self.interpolate(sd, func)

    @abc.abstractmethod
    def assemble_nat_bc(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray], b_faces: np.ndarray
    ) -> np.ndarray:
        r"""
        Assembles the natural boundary condition term
        :math:`(\text{tr}(q), p)_{\partial\Omega}`, where :math:`\text{tr}`
        denotes the appropriate trace operator for the current space :math:`V_h`
        onto :math:`\partial\Omega`.

        Args:
            sd (pg.Grid): The grid.
            func (Callable): The function representing the natural boundary condition.
            b_faces (np.ndarray): The boundary faces, as a boolean mask or as indices.

        Returns:
            np.ndarray: The assembled natural boundary condition term.
        """

    @abc.abstractmethod
    def get_range_discr_class(self, dim: int) -> Type[pg.Discretization]:
        """
        Returns the range discretization class for the given dimension.

        Args:
            dim (int): The dimension of the range space.

        Returns:
            Type[pg.Discretization]: The range discretization class.
        """

    @abc.abstractmethod
    def proj_to_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        """
        Returns the inclusion matrix that projects the finite element space onto
        the lowest order piecewise polynomial space without loss of information.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The inclusion matrix.
        """

    def assemble_broken_grad_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the broken (element-wise) gradient matrix for the given grid.

        The broken gradient :math:`\nabla_h` acts element-wise on functions in
        the current finite element space :math:`V_h`, mapping to the piecewise
        polynomials of :meth:`pg.Discretization.get_broken_grad_discr`; see
        :meth:`pg.Discretization.proj_to_PwPolynomials` for the projection used.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The assembled broken gradient matrix.
        """
        proj = self.proj_to_PwPolynomials(sd)
        pwp = self.get_PwPolynomials(self.poly_order, self.tensor_order)(self.keyword)
        grad = pwp.assemble_broken_grad_matrix(sd)

        return grad @ proj

    def assemble_broken_directional_derivative(
        self, sd: pg.Grid, vector_field: np.ndarray
    ) -> sps.csc_array:
        r"""
        Assembles the broken (element-wise) directional derivative
        :math:`u \mapsto \boldsymbol{\beta} \cdot \nabla_h u` along a vector field
        :math:`\boldsymbol{\beta}` constant on each cell, mapping to the piecewise
        polynomials of one degree less than the discretization and of the same tensor
        order. This operator is only implemented for scalar- and vector-valued
        functions: for the latter, it is :math:`(\nabla_h \boldsymbol{u})
        \boldsymbol{\beta}`, the directional derivative of each component.

        It is the dot product with the field, see
        :meth:`pg.VecPwPolynomials.assemble_dot_product` and
        :meth:`pg.MatPwPolynomials.assemble_dot_product`, of the broken gradient, see
        :meth:`pg.Discretization.assemble_broken_grad_matrix`. The field is given in
        the ambient coordinates, and only its component in the plane of the grid acts.

        Args:
            sd (pg.Grid): The grid.
            vector_field (np.ndarray): The vector field, of shape (3, num_cells).

        Returns:
            sps.csc_array: The directional derivative matrix.
        """
        grad_space = self.get_broken_grad_discr()(self.keyword)
        dot = grad_space.assemble_dot_product(sd, vector_field)

        return sps.csc_array(dot @ self.assemble_broken_grad_matrix(sd))

    def get_broken_grad_discr(self) -> Type[pg.VecPwPolynomials]:
        """
        Returns the discretization class of the range of the broken gradient, the
        piecewise polynomials of one degree less and one tensor order more than the
        discretization.

        Returns:
            Type[pg.VecPwPolynomials]: The discretization class of the broken
            gradient.
        """
        grad_order = self.tensor_order + 1
        grad_class = self.get_PwPolynomials(self.poly_order - 1, grad_order)
        return cast(Type[pg.VecPwPolynomials], grad_class)

    def assemble_broken_grad_grad_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the broken (element-wise) grad-grad matrix :math:`(\nabla_h u,
        \nabla_h v)` for the given grid.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Dictionary with physical parameters for scaling.

        Returns:
            sps.csc_array: The assembled broken grad-grad matrix.
        """

        grad_space = self.get_broken_grad_discr()(self.keyword)
        M = grad_space.assemble_mass_matrix(sd, data)
        grad = self.assemble_broken_grad_matrix(sd)

        return (grad.T @ M @ grad).tocsc()

    def error_l2(
        self,
        sd: pg.Grid,
        num_sol: np.ndarray,
        ana_sol: Callable[[np.ndarray], np.ndarray],
        relative: bool = True,
        poly_order: int | None = -1,
        data: dict | None = None,
    ) -> float:
        """
        Returns the l2 error computed against an analytical solution given as a
        function. The default behavior interpolates the function as a piecewise
        polynomial of order at least 1.

        This behavior can be overruled by setting poly_order = None. Then the error is
        computed using interpolation, which may result in unexpected superconvergence.

        Args:
            sd (pg.Grid): The grid.
            num_sol (np.ndarray): Vector of the numerical solution.
            ana_sol (Callable): Function that represents the analytical solution.
            relative (bool): Compute the relative error or not. Defaults to True.
            poly_order (int | None): If poly_order is specified as an integer, the
                error is evaluated in a piecewise polynomial space of that order. If it
                is None, we use interpolation. Defaults to -1, the piecewise polynomials
                of the order of the discretization, at least 1.
            data (dict | None): The data of the mass matrix in which the error is
                measured. Defaults to None.

        Returns:
            float: The computed error.
        """
        # Default case in which we use piecewise linears, at least.
        if poly_order == -1:
            poly_order = max(self.poly_order, 1)

        # If poly_order is None, then we use the interpolant of the space.
        if poly_order is None:
            int_sol = self.interpolate(sd, ana_sol)
            mass = self.assemble_mass_matrix(sd, data)

            norm = (int_sol @ mass @ int_sol.T) if relative else 1

            diff = num_sol - int_sol
            return np.sqrt(diff @ mass @ diff.T / norm)

        # If poly_order is specified, we compare the solutions in a piecewise polynomial
        # space
        else:
            poly_space = self.get_PwPolynomials(poly_order, self.tensor_order)(
                self.keyword
            )
            proj_sol = pg.proj_to_PwPolynomials(self, sd, poly_order) @ num_sol

            return poly_space.error_l2(
                sd, proj_sol, ana_sol, relative, poly_order=None, data=data
            )


class VDiscretization(Discretization):
    """
    Abstract class for PyGeoN virtual discretization methods.
    """

    def get_PwPolynomials(
        self, poly_order: int, tensor_order: int
    ) -> Type[pg.PwPolynomials] | Type[pg.VecPwPolynomials]:
        """
        Returns the piecewise monomial discretization class based on the polynomial
        order and the tensor order. This overwrites the method from the Discretization
        parent class so that monomials are used instead of barycentric polynomials.

        Args:
            poly_order (int): The polynomial order.
            tensor_order (int): The tensor order.

        Returns:
            Type[pg.PwPolynomials] | Type[pg.VecPwPolynomials]: The corresponding
            piecewise polynomial discretization class.
        """
        return pg.get_PwMonomials(poly_order, tensor_order)

    def assemble_lumped_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        """
        Lumped mass matrices are only implemented for some virtual spaces, so that the
        general case raises an error.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Dictionary with physical parameters for scaling.

        Raises:
            NotImplementedError: Unless the virtual space overrides this method.
        """
        raise NotImplementedError(
            f"The lumped mass matrix is not implemented for {type(self).__name__}"
        )

    def proj_to_higher_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        """
        Projections to a higher order are only implemented for some virtual spaces, so
        that the general case raises an error.

        Args:
            sd (pg.Grid): The grid.

        Raises:
            NotImplementedError: Unless the virtual space overrides this method.
        """
        raise NotImplementedError(
            f"The projection to a higher order is not implemented for "
            f"{type(self).__name__}"
        )

    def assemble_dofs_of_monomials(self, sd: pg.Grid) -> sps.csc_array:
        """
        Returns the matrix :math:`D` whose rows are the local degrees of freedom of
        :meth:`pg.VDiscretization.assemble_global_to_local_dofs` applied to the local
        monomial basis functions.

        Args:
            sd (pg.Grid): The grid.

        Raises:
            NotImplementedError: Unless the virtual space overrides this method.
        """
        raise NotImplementedError(
            f"The dofs of the monomials are not implemented for {type(self).__name__}"
        )

    def assemble_global_to_local_dofs(
        self, sd: pg.Grid
    ) -> Tuple[sps.csc_array, np.ndarray]:
        """
        Returns the map from the degrees of freedom to the local ones of each cell, in
        which the degrees of freedom shared by several cells are repeated.

        Args:
            sd (pg.Grid): The grid.

        Raises:
            NotImplementedError: Unless the virtual space overrides this method.
        """
        raise NotImplementedError(
            f"The local dofs are not implemented for {type(self).__name__}"
        )

    def assemble_stabilization(
        self, sd: pg.Grid, cell_weights: np.ndarray
    ) -> sps.csc_array:
        """
        Returns the stabilization term :math:`S` that measures the discrepancy between
        the basis function and its projection onto the monomials. This is computed by
        evaluating the local degrees of freedom for the monomial projections.

        Args:
            sd (pg.Grid): The grid.
            cell_weights (np.ndarray): The scaling of the stabilization on each cell.

        Returns:
            sps.csc_array: The stabilization matrix S.
        """
        D = self.assemble_dofs_of_monomials(sd)
        proj = self.proj_to_PwPolynomials(sd)

        Pi = D @ proj

        # The identity maps the dofs to the local ones of each cell. These can be
        # compared with the output from Pi.
        Id, cells = self.assemble_global_to_local_dofs(sd)

        S = (Id - Pi).T @ sps.diags_array(cell_weights[cells]) @ (Id - Pi)

        return S.tocsc()

    def compute_mean_weight(self, sd: pg.Grid, data: dict | None = None) -> np.ndarray:
        """
        Computes the mean eigenvalue of the second-order tensor on the tangent space of
        the grid, times the weight. The stabilization is scaled with this value.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Dictionary with physical parameters for scaling.

        Returns:
            np.ndarray: The value for each cell.
        """
        tensor = pg.get_cell_data(
            sd, data, self.keyword, pg.SECOND_ORDER_TENSOR, pg.MATRIX
        )
        weight = pg.get_cell_data(sd, data, self.keyword, pg.WEIGHT)

        R = sd.rotation_matrix
        trace = np.einsum("ij,jkc,ik->c", R, tensor.values, R)

        return weight * trace / sd.dim
