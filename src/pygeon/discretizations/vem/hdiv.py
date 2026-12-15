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
    which it takes the interpolation and the natural boundary condition, on polygonal
    grids.

    At each node of a cell, the degrees of freedom of the two faces that meet there give
    the value of the vector field, and the trace on each face is linear between these
    values. The projection on the linear vector fields is computed from the trace. On
    triangles, the mass matrix is the one of :class:`pg.BDM1`.
    """

    poly_order = 1
    """Polynomial degree of the basis functions"""

    tensor_order = pg.VECTOR
    """Vector-valued discretization"""

    defined_on_dim = np.array([False, False, True, False])
    """Defined only on 2D grids"""

    def get_faces_of_cell_nodes(
        self, sd: pg.Grid
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Lists the cell-node pairs, in the order of
        :meth:`pg.VLagrange1.assemble_dofs_of_monomials`, and the two faces of the cell
        that meet at the node.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: The node and the cell of each
            pair, and the faces, of shape (2, num_pairs).

        Raises:
            NotImplementedError: If the grid is not two-dimensional.
            ValueError: If the faces of a cell that meet at one of its nodes are not
                two.
        """
        match sd.dim:
            case 2:
                nodes, cells, _ = sps.find(sd.cell_nodes())
            case _:
                raise NotImplementedError(
                    f"VBDM1 is only implemented in 2D, not {sd.dim}D"
                )

        # Column i contains the faces that are connected to both the cell and the node
        # of the pair i
        node_faces = sd.face_nodes.T.tocsc()
        pair_faces = sd.cell_faces[:, cells] * node_faces[:, nodes]

        num_faces = np.diff(pair_faces.indptr)
        if np.any(num_faces != 2):
            i = np.argmax(num_faces != 2)
            raise ValueError(
                "VBDM1 needs two faces of the cell at each of its nodes, but cell "
                f"{cells[i]} has {num_faces[i]} at node {nodes[i]}"
            )

        return nodes, cells, pair_faces.indices.reshape((2, -1), order="F")

    def eval_at_cell_nodes(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the matrix for evaluating the vector field at the nodes of each cell.
        At a node of the faces :math:`f` and :math:`g`, the value is the vector
        :math:`q` such that :math:`q \cdot n_f` and :math:`q \cdot n_g` are the degrees
        of freedom, with the normals scaled by the face areas.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The evaluation matrix, with a row for each component and
            cell-node pair, with the pair index varying fastest, and a column for each
            degree of freedom.

        Raises:
            ValueError: If two consecutive faces of a cell are aligned, since the
                degrees of freedom do not determine the value at their common node.
        """
        nodes, cells, faces = self.get_faces_of_cell_nodes(sd)
        num_pairs = nodes.size

        # The arrays have the shape (component, face of the pair, pair)
        normals = (sd.rotation_matrix @ sd.face_normals)[:, faces]

        # The basis function of a dof is tangent to the other face of the pair
        other_normals = normals[:, ::-1]
        other_tangents = np.array([-other_normals[1], other_normals[0]])
        normal_comp = np.sum(other_tangents * normals, axis=0)

        # The normal component vanishes with the angle between the two faces
        sines = normal_comp[0] / np.prod(sd.face_areas[faces], axis=0)
        if np.any(np.abs(sines) < 1e-10):
            i = np.argmin(np.abs(sines))
            raise ValueError(
                "VBDM1 does not support aligned consecutive faces, but the faces "
                f"{faces[:, i]} of cell {cells[i]} are aligned at node {nodes[i]}"
            )
        data_IJ = other_tangents / normal_comp

        pairs = np.arange(num_pairs)
        rows_I = pairs + num_pairs * np.arange(sd.dim)[:, None, None]
        dofs = self.get_dof_enumeration(sd)[nodes, faces].toarray()

        rows_I = np.broadcast_to(rows_I, data_IJ.shape)
        cols_J = np.broadcast_to(dofs, data_IJ.shape)

        return sps.csc_array(
            (data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel())),
            shape=(sd.dim * num_pairs, self.ndof(sd)),
        )

    def proj_to_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Constructs the projection matrix from :class:`pg.VBDM1` to the
        :class:`pg.VecPwMLinears` space. On each cell :math:`K`, the projection
        :math:`\Pi q` is the linear vector field that satisfies

        .. math::

            (\Pi q, w)_K = (q, w)_K

        for all linear vector fields :math:`w`, with the right-hand side computed from
        the trace of :math:`q`, see :meth:`pg.VBDM1.assemble_proj_rhs`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: A sparse array in CSC format representing the projection from
                VBDM1 to VecPwMLinears.
        """
        lhs = pg.VecPwMLinears(self.keyword).assemble_mass_matrix(sd)
        rhs = self.assemble_proj_rhs(sd)

        return pg.block_diag_solver(lhs, rhs)

    def assemble_proj_rhs(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the products :math:`(q, w)_K` of the basis functions with the
        monomials of :class:`pg.VecPwMLinears`. Each monomial is a combination of a
        gradient :math:`\nabla m` and of the rotation
        :math:`x^\perp = (-x_2, x_1) = -\nabla^\perp |x|^2 / 2`, with
        :math:`\nabla^\perp = (\partial_2, -\partial_1)` and :math:`x` centered in the
        cell. The products are defined by the integration by parts, with the divergence
        and the rotation of :math:`q` replaced by their means on the cell:

        .. math::

            (q, \nabla m)_K &= (q \cdot n, m - \bar m)_{\partial K}, \\
            (q, x^\perp)_K &= (q \cdot t, r - \bar r)_{\partial K},
            \quad r = |x|^2 / 2,

        with :math:`t` the counterclockwise tangent and the bar denoting the mean on the
        cell. The right-hand sides only depend on the values of :math:`q` at the nodes,
        and they are exact for the linear vector fields.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The matrix with a row for each monomial and cell, with the
            cell index varying fastest, and a column for each degree of freedom.
        """
        nodes, cells, faces = self.get_faces_of_cell_nodes(sd)
        num_pairs = nodes.size
        diams = sd.cell_diameters()

        # The outward normals and the counterclockwise tangents, scaled by the face
        # areas. The arrays have the shape (component, face of the pair, pair)
        orient = sd.cell_faces[faces, cells].toarray()
        normals = (sd.rotation_matrix @ sd.face_normals)[:, faces] * orient
        tangents = np.array([-normals[1], normals[0]])

        # The coordinates in the plane of the grid
        node_coords = sd.rotation_matrix @ sd.nodes
        face_centers = sd.rotation_matrix @ sd.face_centers
        cell_centers = sd.rotation_matrix @ sd.cell_centers

        def eval_potentials(coords: np.ndarray) -> np.ndarray:
            """
            Helper function to evaluate {x, y, x^2 / 2, xy, y^2 / 2}, with (x, y) the
            coordinates centered in the cell of each pair and scaled with its diameter.
            """
            x = (coords[0] - cell_centers[0, cells]) / diams[cells]
            y = (coords[1] - cell_centers[1, cells]) / diams[cells]
            return np.array([x, y, x**2 / 2, x * y, y**2 / 2])

        # The means on the cells. They are zero for the linears, while the integrals of
        # the quadratics are in the mass matrix of PwMLinears
        mass = pg.PwMLinears(self.keyword).assemble_mass_matrix(sd)
        _, xx, yy = mass.diagonal().reshape((3, -1))
        _, xy = mass.diagonal(sd.num_cells).reshape((2, -1))
        zero = np.zeros(sd.num_cells)
        means = np.array([zero, zero, xx / 2, xy, yy / 2]) / sd.cell_volumes

        # The means on each face of m - \bar m times the linear function equal to one at
        # the node of the pair and zero at the other node. Simpson's rule is exact
        vals_at_nodes = eval_potentials(node_coords[:, nodes])
        vals_at_fc = eval_potentials(face_centers[:, faces])
        face_means = (vals_at_nodes[:, None] + 2 * vals_at_fc) / 6
        face_means -= means[:, None, cells] / 2

        # The products with the gradients and with the rotation, in the scaled
        # coordinates, in terms of the components of the value of q at the node
        m_x, m_y, m_xx, m_xy, m_yy = face_means
        grad_x, grad_y = normals * m_x, normals * m_y
        grad_xx, grad_xy, grad_yy = normals * m_xx, normals * m_xy, normals * m_yy
        rotation = tangents * (m_xx + m_yy)

        # The monomials of VecPwMLinears are (1, x, y) for the first component and then
        # for the second one. The gradient of xy is (y, x) and the rotation is (-y, x)
        products = np.array(
            [
                grad_x,
                grad_xx,
                (grad_xy - rotation) / 2,
                grad_y,
                (grad_xy + rotation) / 2,
                grad_yy,
            ]
        )

        # Sum over the two faces of the pair, and undo the scaling of the derivatives
        data_IJ = products.sum(axis=2) * diams[cells]
        rows_I = cells + sd.num_cells * np.arange(6)[:, None, None]
        cols_J = np.arange(num_pairs) + num_pairs * np.arange(sd.dim)[:, None]

        rows_I = np.broadcast_to(rows_I, data_IJ.shape)
        cols_J = np.broadcast_to(cols_J, data_IJ.shape)
        products_at_nodes = sps.csc_array(
            (data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel()))
        )

        return products_at_nodes @ self.eval_at_cell_nodes(sd)

    def assemble_stabilization(
        self, sd: pg.Grid, cell_weights: np.ndarray
    ) -> sps.csc_array:
        """
        Returns the stabilization term :math:`S` that measures the discrepancy between
        the basis function and its projection onto the monomials. This is computed by
        evaluating both at the nodes of each cell.

        Args:
            sd (pg.Grid): The grid.
            cell_weights (np.ndarray): The scaling of the stabilization on each cell.

        Returns:
            sps.csc_array: The stabilization matrix S.
        """
        # The values at the nodes of the scalar monomials, for each component
        D = pg.VLagrange1(self.keyword).assemble_dofs_of_monomials(sd)
        D = sps.block_diag([D] * sd.dim).tocsc()

        eval_at_nodes = self.eval_at_cell_nodes(sd)
        discrepancy = eval_at_nodes - D @ self.proj_to_PwPolynomials(sd)

        _, cells, _ = self.get_faces_of_cell_nodes(sd)
        weights = sps.diags_array(np.tile(cell_weights[cells], sd.dim))

        S = discrepancy.T @ weights @ discrepancy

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
        # tangent space of the grid, times the weight, and with the mean cell volume
        # per node
        inv_K = pg.get_cell_data(
            sd, data, self.keyword, pg.SECOND_ORDER_TENSOR, pg.MATRIX
        )
        weight = pg.get_cell_data(sd, data, self.keyword, pg.WEIGHT)
        R = sd.rotation_matrix
        trace = np.einsum("ij,jkc,ik->c", R, inv_K.values, R) / sd.dim

        num_cell_nodes = np.diff(sd.cell_nodes().indptr)
        cell_weights = weight * trace * sd.cell_volumes / num_cell_nodes

        M = super().assemble_mass_matrix(sd, data)
        M += self.assemble_stabilization(sd, cell_weights=cell_weights)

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
