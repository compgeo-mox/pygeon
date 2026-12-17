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
        monomials_at_fc = p1.eval_at_coords(sd, sd.face_centers[:, faces], cells)[1:]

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

    def assemble_global_to_local_dofs(
        self, sd: pg.Grid
    ) -> Tuple[sps.csc_array, np.ndarray]:
        """
        Returns the map from the degrees of freedom to the local ones of each cell, i.e.
        from the faces to the cell-face pairs.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            Tuple[sps.csc_array, np.ndarray]: The map, with a row for each cell-face
            pair, and the cell of each pair.
        """
        faces, cells, _ = sps.find(sd.cell_faces)
        Id = sps.csc_array((np.ones_like(faces), (np.arange(faces.size), faces)))

        return Id, cells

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
        scaling = sd.cell_diameters() ** (2 - sd.dim)
        cell_weights = self.compute_mean_weight(sd, data) * scaling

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
    which it takes the interpolation and the natural boundary condition, on polygonal
    grids.

    At each node of a cell, the degrees of freedom of the faces that meet there give the
    value of the vector field, and the trace on each face is linear between these
    values. The projection on the linear vector fields is computed from the trace. On
    segments and triangles, the mass matrix and the lumped one are the ones of
    :class:`pg.BDM1`.
    """

    poly_order = 1
    """Polynomial degree of the basis functions"""

    tensor_order = pg.VECTOR
    """Vector-valued discretization"""

    defined_on_dim = np.array([False, True, True, False])
    """Defined on 1D and 2D grids"""

    def proj_to_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Constructs the projection matrix from :class:`pg.VBDM1` to the
        :class:`pg.VecPwMLinears` space. On each cell :math:`K`, the projection
        :math:`\Pi q` is the linear vector field that satisfies

        .. math::

            (\Pi q, \nabla m)_K = (q, \nabla m)_K, \quad
            (\Pi q, r_{ij})_K = (q, r_{ij})_K

        for all the monomials :math:`m` of :class:`pg.PwMQuadratics` and the rotations
        :math:`r_{ij} = x_i e_j - x_j e_i` around the cell center, with :math:`i < j`.
        There is no rotation in 1D, and one in 2D. The last product is also the one of a
        gradient, since :math:`q \cdot r_{ij} = (q_j e_i - q_i e_j) \cdot \nabla |x|^2
        / 2`. The right-hand sides are given by
        :meth:`pg.VBDM1.assemble_gradient_moments`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: A sparse array in CSC format representing the projection from
                VBDM1 to VecPwMLinears.
        """
        # The test functions in the basis of VecPwMLinears, one for each column: the
        # gradients of the monomials, without the zero gradient of the constant
        p2 = pg.PwMQuadratics(self.keyword)
        gradients = p2.assemble_broken_grad_matrix(sd)[:, sd.num_cells :]

        # Their products with q
        moments = self.assemble_gradient_moments(sd)
        q_at_nodes = self.eval_at_cell_nodes(sd)

        test_blocks = [gradients]
        rhs_blocks = [moments @ q_at_nodes]

        # The sum of the squares |x|^2, among the linear monomials and the products of
        # two coordinates
        first, second = np.triu_indices(sd.dim)
        is_square = np.concatenate((np.zeros(sd.dim), first == second))
        squares = sps.kron(is_square[:, None], sps.eye_array(sd.num_cells))

        linears_identity = sps.eye_array(gradients.shape[0] // sd.dim)
        pairs_identity = sps.eye_array(q_at_nodes.shape[0] // sd.dim)

        for i, j in zip(*np.triu_indices(sd.dim, k=1)):
            # The matrix that maps the gradient of |x|^2 to 2 r_ij
            rotation = np.zeros((sd.dim, sd.dim))
            rotation[j, i] = 1
            rotation[i, j] = -1
            rotate = sps.kron(rotation, linears_identity)
            test_blocks.append(rotate @ gradients @ squares)

            # The product with q is the one of the gradient with q rotated backwards
            rotated_q = sps.kron(rotation.T, pairs_identity) @ q_at_nodes
            rhs_blocks.append(squares.T @ moments @ rotated_q)

        # The left-hand side is given by the products of the test functions
        test_functions = sps.hstack(test_blocks).tocsc()
        mass = pg.VecPwMLinears(self.keyword).assemble_mass_matrix(sd)
        lhs = test_functions.T @ mass @ test_functions

        # Ready to solve.
        proj = pg.block_diag_solver(lhs.tocsc(), sps.vstack(rhs_blocks).tocsc())

        # The projection is now in terms of the test functions, and we put it into the
        # basis of the VecPwMLinears.
        return (test_functions @ proj).tocsc()

    def assemble_gradient_moments(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the products :math:`(q, \nabla m)_K` of a vector field, given by its
        values at the nodes of the cell, with the gradients of the monomials of
        :class:`pg.PwMQuadratics`, without the constant one. The products are computed
        with the integration by parts

        .. math::

            (q, \nabla m)_K = (q \cdot n, m - \bar m)_{\partial K},

        with :math:`\bar m` the mean on the cell, in which the divergence of :math:`q`
        is replaced by its mean. This is exact for the linear vector fields.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The matrix with a row for each monomial and cell, with the
            cell index varying fastest, and a column for each component and cell-node
            pair, as the rows of :meth:`pg.VBDM1.eval_at_cell_nodes`.
        """
        nodes, cells, faces = self.get_faces_of_cell_nodes(sd)

        # The mean on each cell of the monomials, without the constant one. The products
        # with the constant are in the first row
        p2 = pg.PwMQuadratics(self.keyword)
        means = p2.compute_monomial_products(sd)[0, 1:] / sd.cell_volumes

        # The value at the node contributes to the integrals on the faces of the cell
        # that meet there. Subtract the mean of m, times the moment of the constant
        trace_moments = self.compute_trace_moments(sd, p2, nodes, cells, faces)
        integrals = trace_moments[1:] - means[:, None, cells] * trace_moments[0]

        # The outward normals, scaled by the face area
        orient = sd.cell_faces[faces, cells].toarray()
        normals = (sd.rotation_matrix @ sd.face_normals)[:, faces] * orient

        # Sum over the faces of the pair
        data_IJ = np.einsum("mfp,cfp->mcp", integrals, normals)

        rows_I = cells + sd.num_cells * np.arange(means.shape[0])[:, None, None]
        cols_J = np.arange(nodes.size) + nodes.size * np.arange(sd.dim)[:, None]

        rows_I = np.broadcast_to(rows_I, data_IJ.shape)
        cols_J = np.broadcast_to(cols_J, data_IJ.shape)

        return sps.csc_array((data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel())))

    def compute_trace_moments(
        self,
        sd: pg.Grid,
        monomials: pg.PwMPolynomials,
        nodes: np.ndarray,
        cells: np.ndarray,
        faces: np.ndarray,
    ) -> np.ndarray:
        r"""
        Computes the means on the faces of the products :math:`\varphi_v m`, with
        :math:`m` the monomials of a cell and :math:`\varphi_v` the function that gives
        the trace on the face from the value at its node :math:`v`. This is the basis
        function of :class:`pg.VLagrange1` on the face: one in 1D, and linear on the
        segment in 2D.

        Args:
            sd (pg.Grid): The grid.
            monomials (pg.PwMPolynomials): The space of the monomials.
            nodes (np.ndarray): The node of each cell-node pair.
            cells (np.ndarray): The cell of each pair.
            faces (np.ndarray): The faces of each pair, of shape (sd.dim, num_pairs).

        Returns:
            np.ndarray: The means, of shape (num_monomials, sd.dim, num_pairs), with
            the faces of the pair in the second axis.

        Raises:
            NotImplementedError: If the grid is not one- or two-dimensional.
        """
        match sd.dim:
            case 1 | 2:
                # In 2D, phi_v is one at the node and zero at the other node of the
                # face, so that Simpson's rule is exact. In 1D the face is the node, and
                # this is the value there
                at_nodes = monomials.eval_at_coords(sd, sd.nodes[:, nodes], cells)
                at_face_centers = [
                    monomials.eval_at_coords(sd, sd.face_centers[:, face], cells)
                    for face in faces
                ]
                values = at_nodes[:, None] + 2 * np.stack(at_face_centers, axis=1)

                return values / (3 * sd.dim)
            case _:
                raise NotImplementedError(
                    f"VBDM1 is only implemented in 1D and 2D, not {sd.dim}D"
                )

    def get_faces_of_cell_nodes(
        self, sd: pg.Grid
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Lists the cell-node pairs, in the order of
        :meth:`pg.VLagrange1.assemble_dofs_of_monomials`, and the faces of the cell that
        meet at the node. These are assumed to be as many as the dimension of the grid.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: The node and the cell of each
            pair, and the faces, of shape (sd.dim, num_pairs).
        """
        nodes, cells, _ = sps.find(sd.cell_nodes())

        # Column i contains the faces that are connected to both the cell and the node
        # of the pair i
        node_faces = sd.face_nodes.T.tocsc()
        pair_faces = sd.cell_faces[:, cells] * node_faces[:, nodes]

        return nodes, cells, pair_faces.indices.reshape((sd.dim, -1), order="F")

    def get_dofs_of_cell_nodes(
        self, sd: pg.Grid, nodes: np.ndarray, faces: np.ndarray
    ) -> np.ndarray:
        """
        Lists the degrees of freedom at the nodes of each cell, one for each of the
        faces of :meth:`pg.VBDM1.get_faces_of_cell_nodes`.

        Args:
            sd (pg.Grid): The grid.
            nodes (np.ndarray): The node of each cell-node pair.
            faces (np.ndarray): The faces of each pair, of shape (sd.dim, num_pairs).

        Returns:
            np.ndarray: The degrees of freedom, of shape (sd.dim, num_pairs).
        """
        # The dofs at each face, one for each of its nodes, are numbered as in BDM1. The
        # lookup matrix has the index of the dof in the entry (node, face)
        dofs_at_face = np.reshape(np.arange(self.ndof(sd)), (sd.num_faces, -1), "F")
        dof_lookup = sd.face_nodes.copy()
        dof_lookup.data = dofs_at_face.ravel()

        return dof_lookup[nodes, faces].toarray()

    def eval_at_cell_nodes(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the matrix for evaluating the vector field at the nodes of each cell.
        At a node, the value is the vector :math:`q` such that, for each face :math:`f`
        of the cell that contains the node, :math:`q \cdot n_f` is the degree of
        freedom, with the normal :math:`n_f` scaled by the face area. These normals must
        be linearly independent, otherwise the degrees of freedom do not determine
        :math:`q`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The evaluation matrix, with a row for each component and
            cell-node pair, with the pair index varying fastest, and a column for each
            degree of freedom.
        """
        nodes, _, faces = self.get_faces_of_cell_nodes(sd)
        num_pairs = nodes.size

        # The matrix of each pair has the normals of its faces in the rows, and maps the
        # value at the node to the dofs. The columns of its inverse are the values of
        # the basis functions
        normals = (sd.rotation_matrix @ sd.face_normals)[:, faces]
        basis = np.linalg.inv(normals.T)

        # From the shape (pair, component, face of the pair) to (component, face of the
        # pair, pair)
        data_IJ = np.moveaxis(basis, 0, -1)

        dofs = self.get_dofs_of_cell_nodes(sd, nodes, faces)

        pairs = np.arange(num_pairs)
        rows_I = pairs + num_pairs * np.arange(sd.dim)[:, None, None]

        rows_I = np.broadcast_to(rows_I, data_IJ.shape)
        cols_J = np.broadcast_to(dofs, data_IJ.shape)

        return sps.csc_array(
            (data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel())),
            shape=(sd.dim * num_pairs, self.ndof(sd)),
        )

    def assemble_dofs_of_monomials(self, sd: pg.Grid) -> sps.csc_array:
        """
        Returns the matrix :math:`D` whose rows are the local degrees of freedom applied
        to the local monomial basis functions. The local degrees of freedom are the
        components of the values at the nodes of each cell.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The matrix D, with a row for each component and cell-node
            pair and a column for each monomial.
        """
        # Each component is a scalar monomial
        D = pg.VLagrange1(self.keyword).assemble_dofs_of_monomials(sd)
        return sps.block_diag([D] * sd.dim).tocsc()

    def assemble_global_to_local_dofs(
        self, sd: pg.Grid
    ) -> Tuple[sps.csc_array, np.ndarray]:
        """
        Returns the map from the degrees of freedom to the local ones of each cell, i.e.
        to the components of the values at its nodes.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            Tuple[sps.csc_array, np.ndarray]: The map, with a row for each component and
            cell-node pair, and the cell of each row.
        """
        _, cells, _ = self.get_faces_of_cell_nodes(sd)
        return self.eval_at_cell_nodes(sd), np.tile(cells, sd.dim)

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
        # The stabilization is scaled with the mean cell volume per node
        scaling = sd.cell_volumes / np.diff(sd.cell_nodes().indptr)
        cell_weights = self.compute_mean_weight(sd, data) * scaling

        M = super().assemble_mass_matrix(sd, data)
        M += self.assemble_stabilization(sd, cell_weights=cell_weights)

        return M

    def assemble_lumped_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the lumped mass matrix :math:`L`, which couples only the degrees of
        freedom at the same node,

        .. math::

            (L q, w) = \sum_K \sum_{v \in K} \sum_{f \ni v} K^{-1} q(v) \cdot
            (\varphi_v, x - x_K)_f \, (w \cdot n_f)(v),

        with :math:`q(v)` the value at the node :math:`v`, see
        :meth:`pg.VBDM1.eval_at_cell_nodes`, :math:`x_K` the cell center, :math:`n_f`
        the outward normal, and :math:`\varphi_v` the trace of
        :meth:`pg.VBDM1.compute_trace_moments`. For a linear pressure :math:`p` and
        :math:`q = -K \nabla p`, the sum on a cell is :math:`-(p - p(x_K), w \cdot
        n)_{\partial K}`, so that the mixed method is exact for the constant fluxes. In
        2D, after the elimination of the fluxes it is the MPFA-O method with the
        pressure continuous at the points :math:`(2 x_f + v) / 3`, with :math:`x_f` the
        face center.

        On polygons the matrix is in general not symmetric. In 2D, it is singular if
        only two cells meet at an inner node and :math:`K` is the same in both: the
        value :math:`q(v)` is also the same, so that the rows of the two faces are
        proportional.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional dictionary with physical parameters for
                scaling.

        Returns:
            sps.csc_array: The lumped mass matrix.
        """
        nodes, cells, faces = self.get_faces_of_cell_nodes(sd)

        # The means of phi_v (x - x_K) on the faces, in the plane of the grid, of shape
        # (component, face of the pair, pair). The linear monomials are (x - x_K) / d
        p1 = pg.PwMLinears(self.keyword)
        trace_moments = self.compute_trace_moments(sd, p1, nodes, cells, faces)
        dist = trace_moments[1:] * sd.cell_diameters()[cells]

        # Multiply by the inverse tensor, in the plane of the grid
        inv_K = pg.get_cell_data(
            sd, data, self.keyword, pg.SECOND_ORDER_TENSOR, pg.MATRIX
        )
        weight = pg.get_cell_data(sd, data, self.keyword, pg.WEIGHT)
        R = sd.rotation_matrix
        inv_K_plane = np.einsum("ai,ijc,bj->abc", R, inv_K.values, R)
        inv_K_dist = np.einsum("abp,bfp->afp", inv_K_plane[:, :, cells], dist)

        # The face area is already in the dofs of w
        orient = sd.cell_faces[faces, cells].toarray()
        data_IJ = weight[cells] * orient * inv_K_dist

        # The rows are the dofs of w, the columns the components of q at the nodes, as
        # the rows of eval_at_cell_nodes
        num_pairs = nodes.size
        rows_I = self.get_dofs_of_cell_nodes(sd, nodes, faces)
        cols_J = np.arange(num_pairs) + num_pairs * np.arange(sd.dim)[:, None, None]

        rows_I = np.broadcast_to(rows_I, data_IJ.shape)
        cols_J = np.broadcast_to(cols_J, data_IJ.shape)

        products = sps.csc_array(
            (data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel())),
            shape=(self.ndof(sd), sd.dim * num_pairs),
        )

        return products @ self.eval_at_cell_nodes(sd)
