"""Module for the discretizations of the matrix L2 space."""

from typing import cast

import numpy as np
import porepy as pp
import scipy.sparse as sps

import pygeon as pg


class MatPwPolynomials(pg.VecPwPolynomials):
    """
    Base class for matrix-valued piecewise polynomial discretizations.
    """

    poly_order: int
    """Polynomial degree of the basis functions"""

    tensor_order: int = pg.MATRIX
    """Matrix-valued discretization"""

    def assemble_dot_product(
        self, sd: pg.Grid, vector_field: np.ndarray
    ) -> sps.csc_array:
        r"""
        Assembles the product :math:`\boldsymbol{\tau} \mapsto \boldsymbol{\tau}
        \boldsymbol{w}` with a vector field :math:`\boldsymbol{w}` constant on each
        cell, from the matrix piecewise polynomials to the vector ones of the same
        order: the dot product of each row of :math:`\boldsymbol{\tau}` with
        :math:`\boldsymbol{w}`, see :meth:`pg.VecPwPolynomials.assemble_dot_product`.

        The rows are the vector components of the matrix piecewise polynomials, as in
        the broken gradient of the vector ones, so that the matrix is

        .. math::

            I_d \otimes W,

        with :math:`W` the dot product of the rows and :math:`d` the dimension of the
        grid.

        Args:
            sd (pg.Grid): The grid.
            vector_field (np.ndarray): The vector field, of shape (3, num_cells).

        Returns:
            sps.csc_array: The dot product matrix.
        """
        vec_discr = cast(pg.VecPwPolynomials, self.base_discr)
        dot = vec_discr.assemble_dot_product(sd, vector_field)
        return self.vectorize(sd.dim, dot)

    def assemble_mass_matrix_elasticity(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles and returns the elasticity inner product matrix, which is given by
        :math:`(A \sigma, \tau)` where

        .. math::

            A \sigma = \frac{1}{2\mu} \left[ \sigma - c
            \text{Tr}(\sigma) I\right]

        with :math:`\mu` and :math:`\lambda` the Lamé constants and

        .. math::

            c = \frac{\lambda}{2\mu + d \lambda}

        where :math:`d` is the dimension. An infinite :math:`\lambda` gives the
        incompressible case, :math:`c = 1/d`.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Data for the assembly.

        Returns:
            sps.csc_array: The mass matrix obtained from the discretization.
        """
        mu = pg.get_cell_data(sd, data, self.keyword, pg.LAME_MU)
        lambda_ = pg.get_cell_data(sd, data, self.keyword, pg.LAME_LAMBDA)

        # Save 1/(2mu) so that it can be read by self
        data_self = pp.initialize_data({}, self.keyword, {pg.WEIGHT: 1 / (2 * mu)})

        # Save the coefficient for the trace contribution
        comp = ~np.isinf(lambda_)
        coeff = 1 / sd.dim / (2 * mu)
        coeff[comp] = (
            lambda_[comp] / (2 * mu[comp] + sd.dim * lambda_[comp]) / (2 * mu[comp])
        )

        data_tr_space = pp.initialize_data({}, self.keyword, {pg.WEIGHT: coeff})

        # Assemble the block diagonal mass matrix
        D = self.assemble_mass_matrix(sd, data_self)
        # Assemble the trace part
        B = self.assemble_trace_matrix(sd)

        # Assemble the piecewise linear mass matrix, to assemble the term
        # (Tr(sigma), Tr(tau))
        scalar_discr = self.get_PwPolynomials(self.poly_order, pg.SCALAR)(self.keyword)
        M = scalar_discr.assemble_mass_matrix(sd, data_tr_space)

        # Compose all the parts and return them
        return D - B.T @ M @ B

    def assemble_deviator_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles and returns the mass matrix for an incompressible material, which is
        given by :math:`(A \sigma, \tau)` where

        .. math::

            A \sigma = \frac{1}{2\mu} \left( \sigma
            - \frac{1}{d} \text{Tr}(\sigma) I \right)

        with :math:`\mu` the shear Lamé constant.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Data for the assembly.

        Returns:
            sps.csc_array: The mass matrix obtained from the discretization.
        """
        mu = pg.get_cell_data(sd, data, self.keyword, pg.LAME_MU)

        param = {pg.LAME_LAMBDA: np.inf, pg.LAME_MU: mu}
        data_ = pp.initialize_data({}, self.keyword, param)

        return self.assemble_mass_matrix_elasticity(sd, data_)

    def assemble_mass_matrix_cosserat(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles and returns the Cosserat inner product, which is given by
        :math:`(A \sigma, \tau)` where

        .. math::

            A \sigma = \frac{1}{2\mu} \left( \text{sym}(\sigma)
            - c \text{Tr}(\sigma) I \right)
            + \frac{1}{2\mu_c} \text{skw}(\sigma)

        with :math:`\mu` and :math:`\lambda` the Lamé constants,
        :math:`\mu_c` the Cosserat couple modulus, and

        .. math::

            c = \frac{\lambda}{2\mu + d \lambda}

        where :math:`d` is the dimension.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Data for the assembly.

        Returns:
            sps.csc_array: The mass matrix obtained from the discretization.
        """
        M = self.assemble_mass_matrix_elasticity(sd, data)

        # Extract the data
        mu = pg.get_cell_data(sd, data, self.keyword, pg.LAME_MU)
        mu_c = pg.get_cell_data(sd, data, self.keyword, pg.LAME_MU_COSSERAT)

        weight = 0.25 * (1 / mu_c - 1 / mu)
        data_ = pp.initialize_data({}, self.keyword, {pg.WEIGHT: weight})

        R_tensor_order: int
        match sd.dim:
            case 2:
                R_tensor_order = pg.SCALAR
            case 3:
                R_tensor_order = pg.VECTOR
            case _:
                raise ValueError("The dimension must be 2 or 3.")

        R_space = self.get_PwPolynomials(self.poly_order, R_tensor_order)(self.keyword)
        R_mass = R_space.assemble_mass_matrix(sd, data_)

        asym = self.assemble_asym_matrix(sd)

        return M + asym.T @ R_mass @ asym

    def assemble_lumped_matrix_elasticity(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the lumped elasticity matrix for the given grid. This is an
        approximation by a quadrature rule of :math:`(A \sigma, \tau)` where :math:`A`
        is the elasticity compliance operator from
        :meth:`pg.MatPwPolynomials.assemble_mass_matrix_elasticity`. An infinite
        :math:`\lambda` gives the incompressible case, as there.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional data dictionary.

        Returns:
            sps.csc_array: The assembled lumped elasticity matrix.
        """
        mu = pg.get_cell_data(sd, data, self.keyword, pg.LAME_MU)
        lambda_ = pg.get_cell_data(sd, data, self.keyword, pg.LAME_LAMBDA)

        # The coefficient of the trace contribution, 1 / d / (2 mu) in the cells with
        # infinite lambda, as in assemble_mass_matrix_elasticity
        comp = ~np.isinf(lambda_)
        weight_M = 1 / sd.dim / (2 * mu)
        weight_M[comp] = (
            lambda_[comp] / (2 * mu[comp] + sd.dim * lambda_[comp]) / (2 * mu[comp])
        )
        weight_D = 1 / (2 * mu)

        # Assemble the block diagonal mass matrix for the base discretization class
        data_D = pp.initialize_data({}, self.keyword, {pg.WEIGHT: weight_D})
        D = self.assemble_lumped_matrix(sd, data_D)

        # Assemble the trace part
        B = self.assemble_trace_matrix(sd)

        # Assemble the piecewise linear mass matrix, to assemble the term
        # (Trace(sigma), Trace(tau))
        data_M = pp.initialize_data({}, self.keyword, {pg.WEIGHT: weight_M})

        scalar_discr = self.get_PwPolynomials(self.poly_order, pg.SCALAR)(self.keyword)
        M = scalar_discr.assemble_lumped_matrix(sd, data_M)

        # Compose all the parts and return them
        return D - B.T @ M @ B

    def assemble_lumped_matrix_cosserat(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the lumped Cosserat matrix for the given grid. This is an
        approximation by a quadrature rule of :math:`(A \sigma, \tau)` where :math:`A`
        is the Cosserat compliance operator from
        :meth:`pg.MatPwPolynomials.assemble_mass_matrix_cosserat`.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional data dictionary.

        Returns:
            sps.csc_array: The assembled lumped Cosserat matrix.
        """
        M = self.assemble_lumped_matrix_elasticity(sd, data)

        mu = pg.get_cell_data(sd, data, self.keyword, pg.LAME_MU)
        mu_c = pg.get_cell_data(sd, data, self.keyword, pg.LAME_MU_COSSERAT)

        R_tensor_order: int
        match sd.dim:
            case 2:
                R_tensor_order = pg.SCALAR
            case 3:
                R_tensor_order = pg.VECTOR
            case _:
                raise ValueError("The dimension must be 2 or 3.")

        weight = 0.25 * (1 / mu_c - 1 / mu)
        data_R = pp.initialize_data({}, self.keyword, {pg.WEIGHT: weight})

        R_space = self.get_PwPolynomials(self.poly_order, R_tensor_order)(self.keyword)
        R_mass = R_space.assemble_lumped_matrix(sd, data_R)

        asym = self.assemble_asym_matrix(sd)

        return M + asym.T @ R_mass @ asym

    def assemble_trace_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles and returns the trace matrix :math:`\text{Tr}(\sigma)` for the
        :class:`pg.MatPwPolynomials` space, mapping from matrix-valued piecewise
        polynomials to scalar piecewise polynomials by extracting the trace
        of the matrix field.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The trace matrix.
        """
        # Extract the number of degrees of freedom for the underlying scalar space.
        scalar_ndof = self.ndof(sd) // (sd.dim**2)

        # The trace of a dxd matrix M is a linear operator acting on M.ravel(). This
        # linear operator is given by the following matrix:
        # 1D: [1]
        # 2D: [1 0 0 1]
        # 3D: [1 0 0 0 1 0 0 0 1]
        trace = np.eye(sd.dim).reshape((1, -1))

        return sps.kron(trace, sps.eye_array(scalar_ndof)).tocsc()

    def assemble_asym_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles and returns the asymmetry matrix for the :class:`pg.MatPwPolynomials`
        space, mapping a matrix-valued function :math:`\sigma` to
        :math:`\sigma_{21} - \sigma_{12}`, a scalar, in 2D and to the vector
        :math:`(\sigma_{32} - \sigma_{23}, \sigma_{13} - \sigma_{31},
        \sigma_{21} - \sigma_{12})` in 3D, so twice the skew-symmetric part
        :math:`\text{skw}(\sigma) = \frac{1}{2}(\sigma - \sigma^T)` written as a scalar
        or a vector.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The asymmetry matrix.

        Raises:
            ValueError: If the grid is neither two nor three-dimensional.
        """
        # Extract the number of degrees of freedom for the underlying scalar space.
        scalar_ndof = self.ndof(sd) // (sd.dim**2)

        # The asymmetry of a dxd matrix M is a linear operator acting on M.ravel(). This
        # linear operator is given by the following matrix:
        match sd.dim:
            case 2:
                asym = np.array([[0, -1, 1, 0]])
            case 3:
                # [0  0 0 0 0 -1  0 1 0]
                # [0  0 1 0 0  0 -1 0 0]
                # [0 -1 0 1 0  0  0 0 0]
                asym = np.zeros((3, 9))
                asym[[0, 1, 2], [7, 2, 3]] = 1
                asym[[0, 1, 2], [5, 6, 1]] = -1
            case _:
                raise ValueError("The grid should be either two or three-dimensional")

        return sps.kron(asym, sps.eye_array(scalar_ndof)).tocsc()

    def assemble_mult_matrix(
        self,
        sd: pg.Grid,
        mult_mat: np.ndarray,
        *,
        right_mult: bool | None = None,
        left_mult: bool | None = None,
    ) -> sps.csc_array:
        """
        Assembles and returns the matrix that multiplies a matrix-valued function A
        in this space with a given elementwise matrix-valued function X.

        Args:
            sd (pg.Grid): The grid.
            mult_mat (np.ndarray): The matrix X to multiply with. It is assumed to be
                a piecewise constant matrix and can be provided with shape
                (d, d, n_cells), (d, d, n_dof), or their flattened equivalents.
            right_mult (bool | None): If True, performs right multiplication (A @ X).
                Exactly one of 'right_mult' or 'left_mult' must be True.
            left_mult (bool | None): If True, performs left multiplication (X @ A).
                Exactly one of 'right_mult' or 'left_mult' must be True.

        Returns:
            sps.csc_array: The multiplication matrix obtained from the discretization.

        Raises:
            ValueError: If exactly one of 'right_mult' or 'left_mult' is not True.
        """
        # Validate that exactly one multiplication direction is specified
        if (right_mult is True) + (left_mult is True) != 1:
            raise ValueError(
                "Exactly one of 'right_mult' or 'left_mult' must be True. "
                f"Got right_mult={right_mult}, left_mult={left_mult}."
            )

        # Reshape the multiplication matrix so that we can easily access its components
        # per cell.
        mult_mat = mult_mat.reshape((sd.dim, sd.dim, -1))

        # If one matrix is given per element, then we need to tile its values according
        # to the number of degrees of freedom per element.
        if mult_mat.shape[-1] * self.ndof_per_element(sd.dim) == self.ndof(sd):
            mult_mat = np.tile(mult_mat, self.ndof_per_element(sd.dim) // (sd.dim**2))

        # We create a sparse matrix with diagonal blocks based on the entries in
        # mult_mat.
        identity = np.eye(sd.dim)
        blocks = [
            [sps.diags_array(mult_ij) for mult_ij in mult_i] for mult_i in mult_mat
        ]

        if right_mult:
            # Right multiplication is achieved by first assembling the block matrix and
            # then applying a Kronecker product to the transpose.
            mult_array = sps.block_array(blocks)
            return sps.kron(identity, mult_array.T).tocsc()
        else:
            # Left multiplication is achieved by first applying a Kronecker product and
            # then assembling the block matrix.
            tiled_blocks = [
                [sps.kron(identity, block) for block in block_row]
                for block_row in blocks
            ]
            return sps.block_array(tiled_blocks).tocsc()

    def assemble_transpose_matrix(self, sd: pg.Grid) -> sps.csc_array:
        """
        Assembles and returns the operator that transposes a matrix-valued function.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The transposition operator.
        """
        # The transpose operator is exactly the map that switches between "C" and "F"
        # order
        rows_I = np.arange(sd.dim**2, dtype=int)
        cols_J = rows_I.reshape((sd.dim, sd.dim)).ravel(order="F")
        data_IJ = np.ones_like(rows_I)
        transp = sps.csc_array((data_IJ, (rows_I, cols_J)))

        # Extract the number of degrees of freedom for the underlying scalar space.
        scalar_ndof = self.ndof(sd) // (sd.dim**2)

        return sps.kron(transp, sps.eye_array(scalar_ndof)).tocsc()

    def assemble_symmetrizing_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles and returns the operator :math:`\text{sym}(\sigma)
        = \frac{1}{2}(\sigma + \sigma^T)` that symmetrizes a matrix-valued function.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The symmetrization operator.
        """
        # Construct the symmetrizing operator, depending on the dimension.
        sym = np.eye(sd.dim**2)
        match sd.dim:
            case 1:
                # The symmetrizing operator in 1D is the identity tensor.
                pass
            case 2:
                sym[np.ix_([1, 2], [1, 2])] = 0.5
            case 3:
                sym[np.ix_([1, 3], [1, 3])] = 0.5
                sym[np.ix_([2, 6], [2, 6])] = 0.5
                sym[np.ix_([5, 7], [5, 7])] = 0.5
            case _:
                raise ValueError(f"Invalid grid dimension, sd.dim is {sd.dim}.")

        # Extract the number of degrees of freedom for the underlying scalar space.
        scalar_ndof = self.ndof(sd) // (sd.dim**2)

        return sps.kron(sym, sps.eye_array(scalar_ndof)).tocsc()

    def assemble_upper_convected_distortion(
        self, sd: pg.Grid, grad_v: np.ndarray
    ) -> sps.csc_array:
        """
        Assembles the term - grad_v * A  - A * grad_v.T, with grad_v a matrix-valued
        function in the matrix piecewise constant space.

        This term appears in the upper-convected derivative of a matrix-valued
        function, and it is the distortion part of the upper-convected derivative.

        Args:
            sd (pg.Grid): The grid.
            grad_v (np.ndarray): The gradient of the velocity, a matrix-valued function
                in the matrix piecewise constant space.

        Returns:
            sps.csc_array: The upper convected distortion matrix obtained from the
            discretization.
        """
        # Transform from dof to actual values
        grad_v_val = grad_v.reshape((sd.dim**2, -1)) / sd.cell_volumes
        grad_v_val = grad_v_val.ravel()

        # We can assemble the two terms separately and then sum them together. The
        # first term is given by grad_v * A, which requires a left multiplication
        # with the velocity gradient.
        grad_v_A = self.assemble_mult_matrix(sd, grad_v_val, left_mult=True)

        # The second term is given by A * grad_v.T, which requires a right
        # multiplication with the transposed velocity gradient.
        disc_grad_v = pg.MatPwConstants(self.keyword)
        grad_v_T = disc_grad_v.assemble_transpose_matrix(sd) @ grad_v_val
        A_grad_v_T = self.assemble_mult_matrix(sd, grad_v_T, right_mult=True)

        return -(grad_v_A + A_grad_v_T)


class MatPwConstants(MatPwPolynomials):
    """
    A class representing the discretization using matrix piecewise constant functions.
    """

    poly_order = 0
    """Polynomial degree of the basis functions"""

    dims = (1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def __init__(self, keyword: str = pg.UNITARY_DATA) -> None:
        """
        Initialize the matrix discretization class.
        The base discretization class is pg.VecPwConstants.

        Args:
            keyword (str): The keyword for the matrix discretization class.
                Defaults to pg.UNITARY_DATA.
        """
        super().__init__(keyword)
        self.base_discr = pg.VecPwConstants(keyword)

    def mat_invert(self, sd: pg.Grid, val: np.ndarray) -> np.ndarray:
        """
        Inverts a matrix-valued function in the matrix piecewise constant space.

        Args:
            sd (pg.Grid): The grid.
            val (np.ndarray): The matrix-valued function to invert. It is assumed to be
                piecewise constant and can be provided with shape (ndof,).

        Returns:
            np.ndarray: The inverted matrix-valued function, with the same shape as val.
        """
        # Reshape the input so that we can easily access its components per cell.
        val_reshaped = val.reshape((sd.dim, sd.dim, -1)) / sd.cell_volumes
        val_reshaped = np.transpose(val_reshaped, (2, 0, 1))  # shape (n_cells, d, d)

        inv_val = np.linalg.inv(val_reshaped)  # shape (n_cells, d, d)

        inv_val = np.transpose(inv_val, (1, 2, 0))  # shape (d, d, n_cells)
        return (sd.cell_volumes * inv_val).ravel()


class MatPwLinears(MatPwPolynomials):
    """
    A class representing the discretization using matrix piecewise linear functions.
    """

    poly_order = 1
    """Polynomial degree of the basis functions"""

    dims = (1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def __init__(self, keyword: str = pg.UNITARY_DATA) -> None:
        """
        Initialize the matrix discretization class.
        The base discretization class is pg.VecPwLinears.

        Args:
            keyword (str): The keyword for the matrix discretization class.
                Defaults to pg.UNITARY_DATA.
        """
        super().__init__(keyword)
        self.base_discr = pg.VecPwLinears(keyword)

    def assemble_corotational_correction(
        self, sd: pg.Grid, rotation: np.ndarray
    ) -> sps.csc_array:
        """
        Assembles and returns the corotational correction matrix for the matrix-valued
        piecewise linears. We assume rotation to be a piecewise constant function.

        Args:
            sd (pg.Grid): The grid.
            rotation (np.ndarray): The rotation, piecewise constant, either a scalar
                field in 2D or a vector field in 3D.

        Returns:
            sps.csc_array: The corotational correction matrix obtained from the
            discretization.

        Raises:
            ValueError: If the grid is neither two nor three-dimensional.
        """
        # Retrieve the discretization for the rotation, it depends on the dimension
        disc_rot: pg.Discretization
        match sd.dim:
            case 2:
                disc_rot = pg.PwConstants(self.keyword)
            case 3:
                disc_rot = pg.VecPwConstants(self.keyword)
            case _:
                raise ValueError("The dimension must be 2 or 3.")

        # The idea is to project the rotation from P0 to P1 to be able to
        # perform the assembly with the P1 asymmetry matrix
        proj_p1 = disc_rot.proj_to_higher_PwPolynomials(sd)

        # Assemble the asymmetry matrix in P1 space
        asym = self.assemble_asym_matrix(sd)

        # Convert the rotation to the Omega tensor, which is in matrix P0 space
        omega = -asym.T @ proj_p1 @ rotation

        # Assemble the multiplication matrices A*Omega and Omega*A used in the
        # corotational correction
        A_omega = self.assemble_mult_matrix(sd, omega, right_mult=True)
        omega_A = self.assemble_mult_matrix(sd, omega, left_mult=True)

        # Return the corotational correction matrix
        return A_omega - omega_A


class MatPwQuadratics(MatPwPolynomials):
    """
    A class representing the discretization using matrix piecewise quadratic functions.
    """

    poly_order = 2
    """Polynomial degree of the basis functions"""

    dims = (1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def __init__(self, keyword: str = pg.UNITARY_DATA) -> None:
        """
        Initialize the matrix discretization class.
        The base discretization class is pg.VecPwQuadratics.

        Args:
            keyword (str): The keyword for the matrix discretization class.
                Defaults to pg.UNITARY_DATA.
        """
        super().__init__(keyword)
        self.base_discr = pg.VecPwQuadratics(keyword)
