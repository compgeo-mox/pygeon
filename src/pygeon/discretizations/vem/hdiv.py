"""Module for the virtual element discretizations of the H(div) space."""

from typing import Type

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

    defined_on_dim = np.array([False, True, True, True])
    """Not defined on the point grid, where the mass matrix fails, see #386"""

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


class VBDM1(pg.BDM1):
    """
    Virtual element discretization of the H(div) space based on :class:`pg.BDM1`, from
    which it takes the interpolation and the natural boundary condition.
    """

    poly_order = 1
    """Polynomial degree of the basis functions"""

    tensor_order = pg.VECTOR
    """Vector-valued discretization"""

    defined_on_dim = np.array([False, False, True, False])
    """Defined only on 2D grids"""

    def assemble_mass_matrix(
        self, sd: pg.Grid, _data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Computes the VEM mass matrix :math:`(q, v)_\Omega` for the Virtual Element
        Method (VEM) in the H(div) space.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional data dictionary.

        Returns:
            sps.csc_array: The assembled mass matrix.

        Notes:
            The mass matrix is computed using the VEM approach.
            The mass matrix is a sparse matrix in compressed sparse column (CSC) format.
        """
        # Allocate the data to store matrix entries
        cell_nodes = sd.cell_nodes()
        size = int(np.sum(np.square(2 * (cell_nodes).sum(axis=0))))

        rows_I = np.empty(size, dtype=int)
        cols_J = np.empty(size, dtype=int)
        data_V = np.empty(size)
        idx = 0

        dof = self.get_dof_enumeration(sd)
        disc_VL1 = pg.VLagrange1(pg.UNITARY_DATA)

        tangents = sd.nodes @ sd.face_ridges
        cell_diams = sd.cell_diameters()

        for cell, diam in enumerate(cell_diams):
            cell_col = np.array([cell])
            faces_loc = sd.cell_faces[:, cell_col].indices

            # Obtain local indices of dofs, ordered by associated node number
            local_dof = dof[:, faces_loc].tocsr().tocoo()
            dof_indx = local_dof.data
            dof_node = local_dof.row
            dof_face = faces_loc[local_dof.col]

            # Compute the values of the basis functions
            swapper = np.arange(dof_face.size)
            swapper[::2] += 1
            swapper[1::2] -= 1
            swapped_tangents = tangents[:, dof_face[swapper]]

            BDM_basis = swapped_tangents / np.sum(
                swapped_tangents * sd.face_normals[:, dof_face], axis=0
            )

            vals = BDM_basis.T @ BDM_basis
            VL_mass = disc_VL1.assemble_loc_mass_matrix(sd, cell, diam, dof_node[::2])
            VL_mass = np.kron(VL_mass, np.ones((2, 2)))

            A = np.multiply(vals, VL_mass)

            # Save values for the local matrix in the global structure
            cols = np.tile(dof_indx, (dof_indx.size, 1))
            loc_idx = slice(idx, idx + cols.size)

            rows_I[loc_idx] = cols.T.ravel()
            cols_J[loc_idx] = cols.ravel()
            data_V[loc_idx] = A.ravel()
            idx += cols.size

        # Construct the global matrices
        return sps.csc_array((data_V, (rows_I, cols_J)))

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

    def eval_at_cell_centers(self, sd: pg.Grid) -> sps.csc_array:
        """
        Assembles the matrix for evaluating the discretization at the cell centers.

        Args:
            sd (pg.Grid): The grid.

        Raises:
            NotImplementedError: This method is not implemented and should be
                overridden in a subclass.
        """
        raise NotImplementedError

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

    def assemble_lumped_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the lumped mass matrix, which is a diagonal approximation of
        :math:`(q, v)_\Omega`, for the given grid and data.

        Args:
            sd (pg.Grid): The grid for which the lumped matrix is assembled.
            data (dict | None): Optional data required for the assembly.

        Raises:
            NotImplementedError: This method is not implemented and should be
                overridden in a subclass.
        """
        raise NotImplementedError
