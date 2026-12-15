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

    def proj_to_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Constructs the projection matrix from :class:`pg.VBDM1` to the
        :class:`pg.VecPwMLinears` space. On each cell :math:`K`, the projection
        :math:`\Pi q` is the linear vector field that satisfies

        .. math::

            (\Pi q, \nabla m)_K = (q, \nabla m)_K, \quad
            (\Pi q, x^\perp)_K = (q, x^\perp)_K

        for all quadratic monomials :math:`m`, with :math:`x^\perp = (-x_2, x_1)` the
        rotation around the cell center. The right-hand sides are computed from the
        trace of :math:`q`, by the integration by parts with the divergence and the
        rotation of :math:`q` replaced by their means on the cell:

        .. math::

            (q, \nabla m)_K &= (q \cdot n, m - \bar m)_{\partial K}, \\
            (q, x^\perp)_K &= (q \cdot t, r - \bar r)_{\partial K},
            \quad r = |x|^2 / 2,

        with :math:`t` the counterclockwise tangent and the bar denoting the mean on the
        cell. They are exact for the linear vector fields.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: A sparse array in CSC format representing the projection from
                VBDM1 to VecPwMLinears.

        Raises:
            NotImplementedError: If the grid is not two-dimensional.
        """
        match sd.dim:
            case 2:
                nodes, cells, faces = self.get_faces_of_cell_nodes(sd)
            case _:
                raise NotImplementedError(
                    f"VBDM1 is only implemented in 2D, not {sd.dim}D"
                )

        # Precomputations
        num_pairs = nodes.size
        diams = sd.cell_diameters()

        # The test functions are the gradients of {x, y, x^2 / 2, xy, y^2 / 2} and the
        # rotation (-y, x), in the coordinates centered in the cell and scaled with its
        # diameter. Each row contains the coefficients with respect to the monomials of
        # VecPwMLinears, i.e. (1, x, y) for the first component and then for the second
        test_functions = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 1, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
                [0, 0, -1, 0, 1, 0],
            ]
        )
        coeffs = sps.kron(test_functions, sps.eye_array(sd.num_cells)).tocsc()

        # The left-hand side is given by the products of the test functions
        mass = pg.VecPwMLinears(self.keyword).assemble_mass_matrix(sd)
        lhs = coeffs @ mass @ coeffs.T

        # The means of the quadratics on the cells are in the mass matrix of PwMLinears
        mass_p1 = pg.PwMLinears(self.keyword).assemble_mass_matrix(sd)
        _, mean_xx, mean_yy = mass_p1.diagonal().reshape((3, -1)) / sd.cell_volumes
        _, mean_xy = mass_p1.diagonal(sd.num_cells).reshape((2, -1)) / sd.cell_volumes

        # For the right-hand side, we need to compute (q \cdot n, m - \bar m) on the
        # faces of the cell, so we evaluate m - \bar m at the nodes and at the face
        # centers.
        centers = sd.rotation_matrix @ sd.cell_centers

        def eval_potentials(coords: np.ndarray) -> np.ndarray:
            """
            Helper function to evaluate {x, y, x^2 / 2, xy, y^2 / 2} minus their means
            at one point, or at one point for each face, of each cell-node pair.
            """
            x, y = np.tensordot(sd.rotation_matrix, coords, 1)
            x = (x - centers[0, cells]) / diams[cells]
            y = (y - centers[1, cells]) / diams[cells]
            return np.array(
                [
                    x,
                    y,
                    (x**2 - mean_xx[cells]) / 2,
                    x * y - mean_xy[cells],
                    (y**2 - mean_yy[cells]) / 2,
                ]
            )

        potentials_at_nodes = eval_potentials(sd.nodes[:, nodes])
        potentials_at_fc = eval_potentials(sd.face_centers[:, faces])

        # On a face, q \cdot n is linear. We integrate the part that is one at the node
        # and zero at the other node of the face, for which Simpson's rule is exact.
        # The arrays end with the axes (face of the pair, pair).
        integrals = (potentials_at_nodes[:, None] + 2 * potentials_at_fc) / 6

        # The outward normals and the counterclockwise tangents, scaled by the face
        # areas, with the components in the first axis
        orient = sd.cell_faces[faces, cells].toarray()
        normals = (sd.rotation_matrix @ sd.face_normals)[:, faces] * orient
        tangents = np.array([-normals[1], normals[0]])

        # The products of the test functions with each component of q at the node. The
        # potential of the rotation is (x^2 + y^2) / 2.
        gradients = integrals[:, None] * normals
        rotation = (integrals[2] + integrals[4]) * tangents
        products = np.concatenate((gradients, rotation[None]))

        # Sum over the faces of the pair, and undo the scaling of the derivatives
        data_IJ = products.sum(axis=2) * diams[cells]
        rows_I = cells + sd.num_cells * np.arange(6)[:, None, None]
        cols_J = np.arange(num_pairs) + num_pairs * np.arange(sd.dim)[:, None]

        rows_I = np.broadcast_to(rows_I, data_IJ.shape)
        cols_J = np.broadcast_to(cols_J, data_IJ.shape)

        products_at_nodes = sps.csc_array(
            (data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel()))
        )
        rhs = products_at_nodes @ self.eval_at_cell_nodes(sd)

        # Ready to solve.
        proj = pg.block_diag_solver(lhs, rhs)

        # The projection is now in terms of the test functions, and we put it into the
        # basis of the VecPwMLinears.
        return coeffs.T @ proj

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

        # The dofs at each face, one for each of its nodes, are numbered as in BDM1. The
        # lookup matrix has the index of the dof in the entry (node, face)
        dofs_at_face = np.reshape(np.arange(self.ndof(sd)), (sd.num_faces, -1), "F")
        dof_lookup = sd.face_nodes.copy()
        dof_lookup.data = dofs_at_face.ravel()
        dofs = dof_lookup[nodes, faces].toarray()

        pairs = np.arange(num_pairs)
        rows_I = pairs + num_pairs * np.arange(sd.dim)[:, None, None]

        rows_I = np.broadcast_to(rows_I, data_IJ.shape)
        cols_J = np.broadcast_to(dofs, data_IJ.shape)

        return sps.csc_array(
            (data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel())),
            shape=(sd.dim * num_pairs, self.ndof(sd)),
        )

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
        proj = self.proj_to_PwPolynomials(sd)

        Pi = D @ proj

        # The values of the basis functions at the nodes of each cell. These can be
        # compared with the output from Pi.
        eval_nodes = self.eval_at_cell_nodes(sd)

        _, cells, _ = self.get_faces_of_cell_nodes(sd)
        weights = sps.diags_array(np.tile(cell_weights[cells], sd.dim))

        S = (eval_nodes - Pi).T @ weights @ (eval_nodes - Pi)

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
