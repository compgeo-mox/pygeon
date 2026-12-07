"""Module for the virtual element discretizations of the H(div) space."""

from typing import Tuple, Type

import numpy as np
import scipy.sparse as sps

import pygeon as pg


class VRT0(pg.VDiscretization, pg.RT0):
    """
    VRT0 class for virtual lowest order Raviart-Thomas discretization.

    Each degree of freedom is the integral over a mesh face.
    """

    poly_order = 0
    """Polynomial degree of the basis functions"""

    tensor_order = pg.VECTOR
    """Vector-valued discretization"""

    dims = (1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def proj_to_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Constructs the projection matrix from :class:`pg.VRT0` to the
        :class:`pg.VecPwMConstants` space. On each cell :math:`K`, the projection
        :math:`\Pi q` is the piecewise constant vector field that satisfies

        .. math::

            (\Pi q, \nabla m)_K = (q, \nabla m)_K

        for all linear monomials :math:`m`. The right-hand side is computable from
        the normal fluxes, since :math:`(q, \nabla m)_K = (q \cdot n, m)_{\partial K}`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: A sparse array in CSC format representing the projection from
                VRT0 to VecPwMConstants.
        """
        # Precomputations
        diams = sd.cell_diameters()
        faces, cells, orient = sps.find(sd.cell_faces)
        p1 = pg.PwMLinears(self.keyword)

        # The left-hand side is given by the stiffness matrix of MonP1 after removing
        # the rows and columns corresponding to the constants.
        stiff_p1 = p1.assemble_broken_grad_grad_matrix(sd)
        lhs = stiff_p1.tocsr()[sd.num_cells :].tocsc()[:, sd.num_cells :]

        # For the right-hand side, we need to compute
        # (q, \nabla m)_K = (q \cdot n, m)_{\partial K} = (q \cdot n) m(x_F)
        # so we evaluate the monomials at the face centers.
        monomials_at_fc = (
            sd.rotation_matrix
            @ (sd.face_centers[:, faces] - sd.cell_centers[:, cells])
            / diams[cells]
        )

        # Each cell-face pair appears dim times: first for all x-components, then y-
        # etc.
        rows_I = (cells + sd.num_cells * np.arange(sd.dim)[:, None]).ravel()
        cols_J = np.tile(faces, sd.dim)
        data_IJ = (monomials_at_fc * orient).ravel()

        rhs = sps.csc_array((data_IJ, (rows_I, cols_J)))

        # Ready to solve.
        proj = pg.block_diag_solver(lhs, rhs)

        # The projection is now in terms of (grad m_i) with m_i a scaled monomial. To
        # put it into the basis of the VecPwMConstants, we need to multiply by the
        # volume.
        proj.data *= (sd.cell_volumes / diams)[proj.indices % sd.num_cells]

        return proj

    def assemble_dofs_of_monomials(self, sd: pg.Grid) -> sps.csc_array:
        """
        Returns the matrix :math:`D` whose rows are the degrees of freedom applied to
        the local monomial basis functions.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The matrix D, with a row for each cell-face pair and a
            column for each monomial.
        """

        # We need to evaluate the VecPwMConstants on the faces. We therefore generate a
        # matrix that has a row for each connected cell-face pair.
        faces, cells, _ = sps.find(sd.cell_faces)

        # Evaluate the monomials and insert the constants.
        vals = sd.rotation_matrix @ (sd.face_normals[:, faces] / sd.cell_volumes[cells])

        # Assemble
        D = sps.hstack(
            [sps.csc_array((row, (np.arange(cells.size), cells))) for row in vals]
        )

        return D

    def assemble_stabilization(
        self, sd: pg.Grid, cell_weights: np.ndarray
    ) -> sps.csc_array:
        """
        Returns the stabilization term :math:`S` that measures the discrepancy between
        the basis function and its projection onto the monomials. This is computed by
        evaluating the original degrees of freedom for the monomial projections.

        Args:
            sd (pg.Grid): The grid.
            cell_weights (np.ndarray): The scaling of the stabilization on each cell.

        Returns:
            sps.csc_array: The stabilization matrix S.
        """

        D = self.assemble_dofs_of_monomials(sd)
        proj = self.proj_to_PwPolynomials(sd)

        Pi = D @ proj

        faces, cells, _ = sps.find(sd.cell_faces)

        # The identity tensor maps the value from the face to the relevant cell-face
        # pairs. These can be compared with the output from Pi.
        Id = sps.csc_array((np.ones_like(faces), (np.arange(faces.size), faces)))

        S = (Id - Pi).T @ sps.diags_array(cell_weights[cells]) @ (Id - Pi)

        return S.tocsc()

    def assemble_mass_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the VEM mass matrix :math:`(K^{-1} q, v)_\Omega` using the
        mixed virtual element method.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional dictionary with physical parameters for
                scaling.

        Returns:
            sps.csc_array: The mass matrix.
        """
        # The stabilization is scaled with the mean eigenvalue of the tensor on the
        # tangent space of the grid, times the weight
        inv_K = pg.get_cell_data(
            sd, data, self.keyword, pg.SECOND_ORDER_TENSOR, pg.MATRIX
        )
        weight = pg.get_cell_data(sd, data, self.keyword, pg.WEIGHT)
        R = sd.rotation_matrix
        trace = np.einsum("ij,jkc,ik->c", R, inv_K.values, R) / sd.dim

        cell_weights = weight * trace * sd.cell_diameters() ** (2 - sd.dim)

        M = super().assemble_mass_matrix(sd, data)
        M += self.assemble_stabilization(sd, cell_weights=cell_weights)

        return M

    def assemble_lumped_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        """
        Assembles the lumped mass matrix using the TPFA-type lumping of
        :meth:`pg.RT0.assemble_lumped_matrix`. This only relies on the cell centers,
        face centers, and face areas, and is therefore valid on polytopal grids.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional dictionary with physical parameters for
                scaling.

        Returns:
            sps.csc_array: The lumped mass matrix.
        """
        return pg.RT0.assemble_lumped_matrix(self, sd, data)

    def get_range_discr_class(self, _dim: int) -> Type[pg.Discretization]:
        """
        Returns the range discretization class of the divergence, the piecewise
        constants.

        Args:
            dim (int): The dimension of the range space.

        Returns:
            Type[pg.Discretization]: The range discretization class.
        """
        return pg.PwMConstants


class VBDM1(pg.VDiscretization, pg.BDM1):
    """
    Virtual element discretization of the H(div) space based on :class:`pg.BDM1`, from
    which it takes the interpolation and the natural boundary condition.

    On each cell, the functions have a linear normal component on each face and a
    constant divergence. On triangles, the mass matrix is the one of :class:`pg.BDM1`.
    """

    poly_order = 1
    """Polynomial degree of the basis functions"""

    tensor_order = pg.VECTOR
    """Vector-valued discretization"""

    dims = (2,)
    """Dimensions of the grids on which the discretization is defined"""

    def get_cell_dofs(
        self, sd: pg.Grid
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Lists the degrees of freedom of each cell. A dof is associated with a face and
        one of its nodes, and appears once for each cell next to the face.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The index of the dof
            and the ones of its cell, face and node, for each cell-dof pair.

        Raises:
            NotImplementedError: If the grid is not two-dimensional.
        """
        if sd.dim != 2:
            raise NotImplementedError(f"VBDM1 is only implemented in 2D, not {sd.dim}D")

        faces, cells, _ = sps.find(sd.cell_faces)

        # Each cell-face pair appears twice, once for each node of the face
        dof_enumeration = self.get_dof_enumeration(sd)[:, faces]
        dofs = dof_enumeration.data
        nodes = dof_enumeration.indices

        return dofs, np.repeat(cells, 2), np.repeat(faces, 2), nodes

    def proj_to_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Constructs the projection matrix from :class:`pg.VBDM1` to the
        :class:`pg.VecPwMLinears` space. On each cell :math:`K`, the projection
        :math:`\Pi q` is the linear vector field that satisfies

        .. math::

            (\Pi q, \nabla m)_K = (q, \nabla m)_K

        for all quadratic monomials :math:`m`. The right-hand side is computable from
        the normal fluxes, since :math:`(q, \nabla m)_K = (q \cdot n, m)_{\partial K} -
        (\nabla \cdot q, m)_K`, with a constant divergence.

        The gradients span all the linear vector fields except for the rotation around
        the cell center. This is fixed by asking that the degrees of freedom of
        :math:`q - \Pi q` are orthogonal to the ones of the rotation.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: A sparse array in CSC format representing the projection from
                VBDM1 to VecPwMLinears.
        """
        # The monomials of VecPwMLinears are (1, x, y) for the first component and then
        # for the second one, in the scaled coordinates (x, y) = (x - c) / diam.
        # The test functions are the gradients of {x, y, x^2 / 2, xy, y^2 / 2}, scaled
        # with the diameter, in terms of these monomials
        gradients = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 1, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ]
        )
        # The rotation (-y, x)
        rotation = np.array([[0, 0, -1, 0, 1, 0]])

        # The degrees of freedom of the rotation, for each cell-dof pair
        D = self.assemble_dofs_of_monomials(sd)
        rotation_dofs = D @ sps.kron(rotation.T, sps.eye_array(sd.num_cells))

        # The left-hand side: the products of the test functions with the monomials
        mass = pg.VecPwMLinears(pg.UNITARY_DATA).assemble_mass_matrix(sd)
        lhs_gradients = sps.kron(gradients, sps.eye_array(sd.num_cells)) @ mass
        lhs = sps.vstack((lhs_gradients, rotation_dofs.T @ D)).tocsc()

        # The right-hand side: the products of the test functions with the basis
        rhs_gradients = self.assemble_gradient_moments(sd)
        rhs_rotation = rotation_dofs.T @ self.get_cell_dof_map(sd)
        rhs = sps.vstack((rhs_gradients, rhs_rotation)).tocsc()

        return pg.block_diag_solver(lhs, rhs)

    def assemble_gradient_moments(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the products :math:`(q, d \nabla m)_K` of the basis functions with the
        gradients of the monomials :math:`\{x, y, x^2 / 2, xy, y^2 / 2\}`, in the
        coordinates centered in the cell and scaled with its diameter :math:`d`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The matrix with a row for each monomial and cell, with the
            cell index varying fastest, and a column for each degree of freedom.
        """
        dofs, cells, faces, nodes = self.get_cell_dofs(sd)
        orient = sd.cell_faces[faces, cells]
        diams = sd.cell_diameters()

        def eval_monomials(coords: np.ndarray) -> np.ndarray:
            """
            Helper function to evaluate the monomials at one point for each cell-dof
            pair.
            """
            x, y = (
                sd.rotation_matrix @ (coords - sd.cell_centers[:, cells]) / diams[cells]
            )
            return np.array([x, y, x**2 / 2, x * y, y**2 / 2])

        # The term (q . n, m) on the face. The normal component is linear, equal to one
        # at the node of the dof and zero at the other one, so that Simpson's rule is
        # exact
        vals_at_nodes = eval_monomials(sd.nodes[:, nodes])
        vals_at_fc = eval_monomials(sd.face_centers[:, faces])
        face_term = (vals_at_nodes + 2 * vals_at_fc) / 6

        # The term (div q, m) on the cell. The flux of the basis function is 1 / 2 and
        # its divergence is constant, so that we need the means of the monomials. These
        # are zero for the linears, while the integrals of the quadratics are given by
        # the mass matrix of PwMLinears
        mass = pg.PwMLinears(pg.UNITARY_DATA).assemble_mass_matrix(sd)
        _, xx, yy = mass.diagonal().reshape((3, -1))
        _, xy = mass.diagonal(sd.num_cells).reshape((2, -1))
        zero = np.zeros(sd.num_cells)
        means = np.array([zero, zero, xx / 2, xy, yy / 2]) / sd.cell_volumes
        cell_term = means[:, cells] / 2

        data_IJ = orient * diams[cells] * (face_term - cell_term)
        rows_I = cells + sd.num_cells * np.arange(5)[:, None]
        cols_J = np.broadcast_to(dofs, data_IJ.shape)

        return sps.csc_array((data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel())))

    def get_cell_dof_map(self, sd: pg.Grid) -> sps.csc_array:
        """
        Returns the map from the degrees of freedom to the cell-dof pairs.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The matrix with a row for each cell-dof pair and a column for
            each degree of freedom.
        """
        dofs, _, _, _ = self.get_cell_dofs(sd)
        return sps.csc_array((np.ones_like(dofs), (np.arange(dofs.size), dofs)))

    def assemble_dofs_of_monomials(self, sd: pg.Grid) -> sps.csc_array:
        """
        Returns the matrix :math:`D` whose rows are the degrees of freedom applied to
        the local monomial basis functions.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The matrix D, with a row for each cell-dof pair and a
            column for each monomial.
        """
        # A dof is the dot product of the value at the node with the normal. We generate
        # a matrix that has a row for each cell-dof pair.
        dofs, cells, faces, nodes = self.get_cell_dofs(sd)
        normals = sd.rotation_matrix @ sd.face_normals[:, faces]

        # Evaluate the scalar monomials at the nodes and insert the constants
        vals = (
            sd.rotation_matrix
            @ (sd.nodes[:, nodes] - sd.cell_centers[:, cells])
            / sd.cell_diameters()[cells]
        )
        vals = np.vstack((np.ones(vals.shape[1]), vals))

        # Multiply each component of the normal with each scalar monomial
        data_IJ = (normals[:, None] * vals).reshape((-1, cells.size))
        rows_I = np.broadcast_to(np.arange(dofs.size), data_IJ.shape)
        cols_J = cells + sd.num_cells * np.arange(data_IJ.shape[0])[:, None]

        return sps.csc_array((data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel())))

    def assemble_stabilization(
        self, sd: pg.Grid, cell_weights: np.ndarray
    ) -> sps.csc_array:
        """
        Returns the stabilization term :math:`S` that measures the discrepancy between
        the basis function and its projection onto the monomials. This is computed by
        evaluating the original degrees of freedom for the monomial projections.

        Args:
            sd (pg.Grid): The grid.
            cell_weights (np.ndarray): The scaling of the stabilization on each cell.

        Returns:
            sps.csc_array: The stabilization matrix S.
        """
        D = self.assemble_dofs_of_monomials(sd)
        proj = self.proj_to_PwPolynomials(sd)

        Pi = D @ proj

        # The identity maps each dof to the relevant cell-dof pairs. These can be
        # compared with the output from Pi.
        Id = self.get_cell_dof_map(sd)
        _, cells, _, _ = self.get_cell_dofs(sd)

        S = (Id - Pi).T @ sps.diags_array(cell_weights[cells]) @ (Id - Pi)

        return S.tocsc()

    def assemble_mass_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the VEM mass matrix :math:`(K^{-1} q, v)_\Omega` using the
        mixed virtual element method.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional dictionary with physical parameters for
                scaling.

        Returns:
            sps.csc_array: The mass matrix.
        """
        # The stabilization is scaled with the mean eigenvalue of the tensor on the
        # tangent space of the grid, times the weight
        inv_K = pg.get_cell_data(
            sd, data, self.keyword, pg.SECOND_ORDER_TENSOR, pg.MATRIX
        )
        weight = pg.get_cell_data(sd, data, self.keyword, pg.WEIGHT)
        R = sd.rotation_matrix
        trace = np.einsum("ij,jkc,ik->c", R, inv_K.values, R) / sd.dim

        M = super().assemble_mass_matrix(sd, data)
        M += self.assemble_stabilization(sd, cell_weights=weight * trace)

        return M

    def proj_to_VRT0(self, sd: pg.Grid) -> sps.csc_array:
        """
        Project the degrees of freedom to the space VRT0.

        Args:
            sd (pg.Grid): The grid on which to project the degrees of freedom.

        Returns:
            sps.csc_array: The projection matrix.
        """
        dof = self.get_dof_enumeration(sd).tocoo()
        return sps.csc_array((np.ones(self.ndof(sd)) / 2, (dof.col, dof.data)))

    def proj_from_RT0(self, sd: pg.Grid) -> sps.csc_array:
        """
        Project the RT0 finite element space onto the H(div) finite element space.

        Args:
            sd (pg.Grid): The grid on which the projection is performed.

        Raises:
            NotImplementedError: This method is not implemented and should be
                overridden in a subclass.
        """
        raise NotImplementedError

    def assemble_diff_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the matrix corresponding to the differential operator.

        The divergence operator :math:`\nabla \cdot` of the H(div) space.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The differential matrix.
        """
        mvem = pg.VRT0(self.keyword)
        VRT0_diff = mvem.assemble_diff_matrix(sd)

        proj_to_vrt0 = self.proj_to_VRT0(sd)
        return VRT0_diff @ proj_to_vrt0

    def get_dof_enumeration(self, sd: pg.Grid) -> sps.csc_array:
        """
        Get the degree of freedom enumeration for a given grid.

        Args:
            sd (pg.Grid): The grid for which to compute the degree of freedom
                enumeration.

        Returns:
            sps.csc_array: The degree of freedom enumeration.
        """
        dof = sd.face_nodes.copy()
        # dof j of face f is numbered f + j * num_faces, as in BDM1
        dof.data = (
            np.arange(sd.num_faces)[:, None] + sd.num_faces * np.arange(sd.dim)[None, :]
        ).ravel()
        return dof
