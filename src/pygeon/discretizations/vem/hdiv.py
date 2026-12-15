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
        rotation around the cell center. The last product is also the one of a gradient,
        since :math:`q \cdot x^\perp = (q_2, -q_1) \cdot \nabla |x|^2 / 2`. The
        right-hand sides are given by :meth:`pg.VBDM1.assemble_gradient_moments`.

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
                # The rows are the test functions, i.e. the gradients of
                # {x, y, x^2 / 2, xy, y^2 / 2} and the rotation (-y, x), in terms of the
                # monomials (1, x, y) of the first component and then of the second one.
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
            case _:
                raise NotImplementedError(
                    f"VBDM1 is only implemented in 2D, not {sd.dim}D"
                )

        cell_identity = sps.eye_array(sd.num_cells)
        coeffs = sps.kron(test_functions, cell_identity).tocsc()

        # The left-hand side is given by the products of the test functions
        mass = pg.VecPwMLinears(self.keyword).assemble_mass_matrix(sd)
        lhs = coeffs @ mass @ coeffs.T

        # The products with the gradients
        moments = self.assemble_gradient_moments(sd)
        q_at_nodes = self.eval_at_cell_nodes(sd)
        rhs_gradients = moments @ q_at_nodes

        # The product with the rotation is the one of (q_2, -q_1) with the gradient of
        # x^2 / 2 + y^2 / 2, so we sum the third and the fifth moments
        pair_identity = sps.eye_array(q_at_nodes.shape[0] // 2)
        rotated_q = sps.kron([[0, 1], [-1, 0]], pair_identity) @ q_at_nodes
        rhs_rotation = sps.kron([[0, 0, 1, 0, 1]], cell_identity) @ moments @ rotated_q

        rhs = sps.vstack((rhs_gradients, rhs_rotation)).tocsc()

        # Ready to solve.
        proj = pg.block_diag_solver(lhs, rhs)

        # The projection is now in terms of the test functions, and we put it into the
        # basis of the VecPwMLinears.
        return coeffs.T @ proj

    def assemble_gradient_moments(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the products :math:`(q, \nabla m)_K` of a vector field, given by its
        values at the nodes of the cell, with the gradients of the monomials
        :math:`\{x, y, x^2 / 2, xy, y^2 / 2\}`, in the coordinates centered in the cell
        and scaled with its diameter. On each face, :math:`q` is linear between the
        values at the nodes. The products are computed with the integration by parts

        .. math::

            (q, \nabla m)_K = (q \cdot n, m - \bar m)_{\partial K},

        with :math:`\bar m` the mean on the cell, in which the divergence of :math:`q`
        is replaced by its mean. This is exact for the linear vector fields.

        Args:
            sd (pg.Grid): The two-dimensional grid.

        Returns:
            sps.csc_array: The matrix with a row for each monomial and cell, with the
            cell index varying fastest, and a column for each component and cell-node
            pair, as the rows of :meth:`pg.VBDM1.eval_at_cell_nodes`.
        """
        nodes, cells, faces = self.get_faces_of_cell_nodes(sd)

        # The means on each cell of the products of the monomials {1, x, y}
        p1 = pg.PwMLinears(self.keyword)
        means = p1.compute_monomial_products(sd) / sd.cell_volumes

        def eval_potentials(coords: np.ndarray) -> np.ndarray:
            """
            Helper function to evaluate each m minus its mean, at the given point of
            each cell-node pair
            """
            _, x, y = p1.eval_at_coords(sd, coords, cells)
            return np.array(
                [
                    x,
                    y,
                    (x**2 - means[1, 1, cells]) / 2,
                    x * y - means[1, 2, cells],
                    (y**2 - means[2, 2, cells]) / 2,
                ]
            )

        # The value at the node contributes to the integrals on the two faces of the
        # cell that meet there
        potentials_at_nodes = eval_potentials(sd.nodes[:, nodes])
        data_IJ = np.zeros((5, sd.dim, nodes.size))

        for face in faces:
            # The trace is one at the node and zero at the other node of the face, so
            # that Simpson's rule is exact
            potentials_at_fc = eval_potentials(sd.face_centers[:, face])
            integrals = (potentials_at_nodes + 2 * potentials_at_fc) / 6

            # The outward normal, scaled by the face area
            orient = sd.cell_faces[face, cells]
            normals = sd.rotation_matrix @ sd.face_normals[:, face] * orient

            data_IJ += integrals[:, None] * normals

        # Undo the scaling of the gradients
        data_IJ *= sd.cell_diameters()[cells]

        rows_I = cells + sd.num_cells * np.arange(5)[:, None, None]
        cols_J = np.arange(nodes.size) + nodes.size * np.arange(sd.dim)[:, None]

        rows_I = np.broadcast_to(rows_I, data_IJ.shape)
        cols_J = np.broadcast_to(cols_J, data_IJ.shape)

        return sps.csc_array((data_IJ.ravel(), (rows_I.ravel(), cols_J.ravel())))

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
