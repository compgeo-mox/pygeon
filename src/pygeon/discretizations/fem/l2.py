"""Module for the discretizations of the L2 space."""

from typing import Callable, Type

import numpy as np
import scipy.sparse as sps

import pygeon as pg


class PwPolynomials(pg.Discretization):
    r"""
    Class implementing the finite element discretization for piecewise polynomials
    of order k :math:`\mathbb{P}_k(\Omega) \subset L^2(\Omega)`, for a generic
    domain :math:`\Omega \subset \mathbb{R}^d`.

    **Degrees of freedom.** On each cell, the degrees of freedom are the values at
    the points of the Lagrange basis, :math:`\lambda = \alpha / k` in barycentric
    coordinates, see :meth:`pg.BernsteinBasis.lagrange_points`. The barycentric
    coordinate :math:`\lambda_i` is the one of the vertex :math:`x_i` of the cell,
    with the vertices in the order of ``sd.cell_nodes()``, i.e. of increasing global
    index. The points are in the order of
    :meth:`pg.BernsteinBasis.compute_multi_indices`: first the vertices, then the
    edges, the faces, and the interior, each subsimplex in the lexicographic order of
    its vertices, and within a subsimplex the multi-indices in decreasing
    lexicographic order. For instance, for the order 3 on a triangle the local
    degrees of freedom are

    ===== ============== ===================
    i     :math:`\alpha` point
    ===== ============== ===================
    0-2   (3, 0, 0), ... the vertices
    3, 4  (2, 1, 0),     the edge x0 x1
          (1, 2, 0)
    5, 6  (2, 0, 1),     the edge x0 x2
          (1, 0, 2)
    7, 8  (0, 2, 1),     the edge x1 x2
          (0, 1, 2)
    9     (1, 1, 1)      the barycenter
    ===== ============== ===================

    For the order 2 on a triangle, the basis functions are
    :math:`\lambda_i (2 \lambda_i - 1)` at the vertices and
    :math:`4 \lambda_i \lambda_j` at the midpoints of the edges, each equal to one at
    its point and zero at the other ones. The piecewise constants are the exception:
    their degree of freedom is the integral on the cell, see :meth:`dof_scaling`.

    **Numbering.** The degree of freedom of the local basis function i on the cell c
    is i * num_cells + c, see :meth:`local_dofs_of_cell`. Hence an operator given by
    the same local matrix L on every cell, up to a factor :math:`w_K` per cell, is
    assembled as

    .. math::

        L \otimes \operatorname{diag}(w_K),

    which is how all the generic methods are built, see ``_assemble_from_local``.

    **Bernstein basis.** The local matrices are computed in the Bernstein basis of
    :class:`pg.BernsteinBasis`, where the mass matrix, the derivatives, and the
    evaluation have a closed form, on the reference simplex: since the map to each
    cell is affine, the barycentric coordinates are the same on all the cells, and
    only the factors :math:`w_K` depend on the geometry. A local matrix :math:`L^B`
    from the Bernstein basis of order n to the one of order m is changed to the
    Lagrange bases of the degrees of freedom as

    .. math::

        L = V_m L^B V_n^{-1},

    with :math:`V_n` the Bernstein--Vandermonde matrix of
    :meth:`pg.BernsteinBasis.to_lagrange`, from the Bernstein to the Lagrange
    coefficients, and :math:`V_n^{-1}` the one of
    :meth:`pg.BernsteinBasis.from_lagrange`. The references for the Bernstein basis
    are in :class:`pg.BernsteinBasis`.

    The generic methods hold for any order, so that a class of a higher order only
    needs to set :attr:`poly_order`. The classes of the orders 0, 1, and 2 override
    some of them, with the same basis.
    """

    poly_order: int
    """Polynomial degree of the basis functions"""

    tensor_order = pg.SCALAR
    """Scalar-valued discretization"""

    def dof_scaling(self, sd: pg.Grid, order: int) -> np.ndarray:
        """
        The factor between the degrees of freedom and the values at the Lagrange
        points in each cell: the cell volumes for the piecewise constants, whose
        degrees of freedom are the integrals on the cells, and one for the other
        orders. The local matrices act on the values, so that the operators divide by
        it on the side of the domain and multiply by it on the side of the range.

        Args:
            sd (pg.Grid): The grid.
            order (int): The polynomial order.

        Returns:
            np.ndarray: The factor of each cell.
        """
        return sd.cell_volumes if order == 0 else np.ones(sd.num_cells)

    def ndof_per_entity(self, dim: int) -> np.ndarray:
        """
        Returns the number of degrees of freedom per geometric entity, ordered by
        the dimension of the entity as [0, 1, 2, 3].
        In this case, all the degrees of freedom of the element are associated with
        the cell.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            np.ndarray: The number of degrees of freedom per entity.
        """
        ndof = len(pg.BernsteinBasis(dim, self.poly_order).multi_indices)
        return np.roll([ndof, 0, 0, 0], dim)  # cells

    def local_dofs_of_cell(self, sd: pg.Grid, c: int) -> np.ndarray:
        """
        Compute the local degrees of freedom (DOFs) indices for a cell.

        Args:
            sd (pg.Grid): The grid.
            c (int): Index of the cell.

        Returns:
            np.ndarray: Array of local DOF indices associated with the cell.
        """
        return sd.num_cells * np.arange(self.ndof_per_element(sd.dim)) + c

    def assemble_mass_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Computes the mass matrix :math:`(\sigma u, v)_\Omega` for
        :math:`u, v \in \mathbb{P}_k(\Omega)` and :math:`\sigma` a scalar, constant on
        each cell. Both domain and range lie in :class:`pg.PwPolynomials`.

        The integral on a cell K is the one on the reference simplex S, of measure
        one, times :math:`|K|`, so that, with the local mass matrix M of
        :meth:`assemble_local_mass`,

        .. math::

            M_\Omega = M \otimes \operatorname{diag}(\sigma_K |K|),

        divided by the square of :meth:`dof_scaling` for the piecewise constants.

        Args:
            sd (pg.Grid): The grid on which to assemble the matrix.
            data (dict | None): Dictionary with possible scaling.

        Returns:
            sps.csc_array: The mass matrix, of shape (ndof, ndof).
        """
        local_mass = self.assemble_local_mass(sd.dim)
        return self._assemble_from_local_mass(sd, local_mass, data)

    def assemble_lumped_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the lumped matrix for the given grid, which is an approximation,
        obtained with a quadrature rule, of the mass matrix
        :math:`(\sigma u, v)_\Omega` for :math:`u, v \in \mathbb{P}_k(\Omega)` and
        :math:`\sigma` a scalar. Both domain and range lie in
        :class:`pg.PwPolynomials` (L2 space). It is assembled as the mass matrix, see
        :meth:`assemble_mass_matrix`, from the local lumped mass matrix of
        :meth:`assemble_local_lumped_mass`.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional data dictionary.

        Returns:
            sps.csc_array: The assembled lumped matrix.
        """
        local_lumped_mass = self.assemble_local_lumped_mass(sd.dim)
        return self._assemble_from_local_mass(sd, local_lumped_mass, data)

    def _assemble_from_local_mass(
        self, sd: pg.Grid, local_mass: np.ndarray, data: dict | None
    ) -> sps.csc_array:
        r"""
        Assembles a mass matrix from its local matrix on the reference simplex, of
        measure one, as :math:`M \otimes \operatorname{diag}(\sigma_K |K|)`, divided by
        the square of :meth:`dof_scaling` for the piecewise constants.

        Args:
            sd (pg.Grid): The grid.
            local_mass (np.ndarray): The local mass matrix.
            data (dict | None): Optional data dictionary, with the weight sigma.

        Returns:
            sps.csc_array: The mass matrix.
        """
        weight = pg.get_cell_data(sd, data, self.keyword, pg.WEIGHT)
        scaling = self.dof_scaling(sd, self.poly_order)
        return self._assemble_from_local(
            local_mass, sd.cell_volumes * weight / scaling**2
        )

    def _assemble_from_local(
        self, local: np.ndarray, cell_factors: np.ndarray
    ) -> sps.csc_array:
        r"""
        Assembles the operator given by the same local matrix L on every cell, up to
        a factor :math:`w_K` per cell, as :math:`L \otimes \operatorname{diag}(w_K)`.

        Args:
            local (np.ndarray): The local matrix L.
            cell_factors (np.ndarray): The factor :math:`w_K` of each cell.

        Returns:
            sps.csc_array: The assembled operator.
        """
        exact_local = pg.drop_small_entries(local)
        return sps.kron(exact_local, sps.diags_array(cell_factors)).tocsc()

    def assemble_diff_matrix(self, sd: pg.Grid) -> sps.csc_array:
        """
        Assembles the matrix corresponding to the differential operator.

        For piecewise polynomials (L2), the differential maps to the zero space, so
        the matrix has no rows, since these are discontinuous functions with no global
        differential.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The differential matrix.
        """
        return sps.csc_array((0, self.ndof(sd)))

    def get_vertex_dof_lookup_array(self, sd: pg.Grid) -> sps.csc_array:
        """
        Assembles a lookup matrix L with the property L[node, cell] = dof_index, the
        degree of freedom of the basis function of the vertex node in cell, with the
        sparsity of ``sd.cell_nodes()``. The vertices are the first d + 1 local
        basis functions, so that the dof of the vertex i of the cell c is
        i * num_cells + c.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The lookup matrix.

        Raises:
            NotImplementedError: For the piecewise constants, which have no degrees
                of freedom at the vertices.
        """
        if self.poly_order == 0:
            raise NotImplementedError("The piecewise constants have no vertex dofs")

        # The dofs of the vertices of each cell, (num_cells, d + 1), in the order of
        # the nodes of the cell in sd.cell_nodes()
        nc = sd.num_cells
        vertex_dofs = np.arange(sd.dim + 1) * nc + np.arange(nc)[:, None]

        dof_array = sd.cell_nodes().astype(int)
        dof_array.data = vertex_dofs.ravel()
        return dof_array

    def assemble_broken_grad_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the broken (element-wise) gradient matrix for the given grid, from
        :math:`\mathbb{P}_k(\Omega)` to :math:`[\mathbb{P}_{k-1}(\Omega)]^d`.

        On each cell K, a polynomial u is a polynomial in the barycentric coordinates
        :math:`\lambda_0, \dots, \lambda_d` of K, so that its gradient follows from the
        chain rule,

        .. math::

            \nabla u = \sum_{i = 0}^d \frac{\partial u}{\partial \lambda_i} \,
            \nabla \lambda_i,

        i.e. the broken gradient is

        .. math::

            \nabla_h = \Lambda \partial,

        with the derivatives :math:`\partial` in the barycentric coordinates of
        :meth:`assemble_partial_lambda`, which do not depend on the cell, and the
        matrix :math:`\Lambda` of the gradients of the barycentric coordinates of
        :meth:`assemble_grad_lambda`, which carries the geometry. The components are
        in blocks of rows, as in :class:`pg.VecPwPolynomials`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The assembled broken gradient matrix.
        """
        partial_lambda = self.assemble_partial_lambda(sd)
        grad_lambda = self.assemble_grad_lambda(sd)

        # The sum over the barycentric coordinates leaves round-off where the
        # gradients cancel, e.g. on the components where grad (lambda_i + lambda_j) = 0
        return pg.drop_small_entries((grad_lambda @ partial_lambda).tocsc())

    def assemble_partial_lambda(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the derivatives :math:`\partial u / \partial \lambda_i` in the
        barycentric coordinates, from :math:`\mathbb{P}_k(\Omega)` to
        :math:`[\mathbb{P}_{k-1}(\Omega)]^{d + 1}`, one polynomial of order k - 1 for
        each of the d + 1 barycentric coordinates. They do not depend on the cell. In
        the Bernstein basis they are the sparse matrices :math:`D^B_i` of
        :meth:`pg.BernsteinBasis.assemble_partial_derivatives`, and in the Lagrange
        bases of the degrees of freedom they are :math:`V_{k-1} D^B_i V_k^{-1}`, with
        the Bernstein--Vandermonde matrices :math:`V_k` of
        :meth:`pg.BernsteinBasis.to_lagrange`. Stacked, and the same on every cell,

        .. math::

            \partial = \begin{bmatrix} V_{k-1} D^B_0 V_k^{-1} \\ \vdots \\
            V_{k-1} D^B_d V_k^{-1} \end{bmatrix} \otimes I.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The derivatives, one block of rows per barycentric
            coordinate.
        """
        dim, k = sd.dim, self.poly_order
        self_bern = pg.BernsteinBasis(dim, k)
        low_bern = pg.BernsteinBasis(dim, k - 1)

        # From the Lagrange to the Bernstein coefficients of order k, and from the
        # Bernstein to the Lagrange coefficients of order k - 1
        from_lagrange = self_bern.from_lagrange()
        to_lagrange = low_bern.to_lagrange()

        # The derivatives in the Lagrange bases, one block of rows per barycentric
        # coordinate
        local = [
            to_lagrange @ D_i @ from_lagrange
            for D_i in self_bern.assemble_partial_derivatives()
        ]
        return self._assemble_from_local(np.vstack(local), np.ones(sd.num_cells))

    def assemble_grad_lambda(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the matrix :math:`\Lambda` that maps the derivatives in the d + 1
        barycentric coordinates, in :math:`[\mathbb{P}_{k-1}(\Omega)]^{d + 1}`, to the
        d components of the gradient, in :math:`[\mathbb{P}_{k-1}(\Omega)]^d`. By the
        chain rule, the component a of the gradient is the sum over i of the
        derivative in :math:`\lambda_i` times :math:`(\nabla \lambda_i)_a`, which is
        constant on each cell, so that :math:`\Lambda` has the diagonal blocks

        .. math::

            \Lambda_{ai} = \operatorname{diag}((\nabla \lambda_i)_a),

        with the gradients of :meth:`compute_grad_lambda` repeated on all the degrees
        of freedom of each cell. For k = 1 the gradient is in :class:`pg.PwConstants`,
        whose degrees of freedom are the integrals on the cells, so that
        :math:`\Lambda` is also multiplied by the cell volumes.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The block matrix of the gradients.
        """
        # The gradients, scaled to the degrees of freedom of the order k - 1
        low_order = self.poly_order - 1
        gradients = self.compute_grad_lambda(sd)
        gradients *= self.dof_scaling(sd, low_order)

        # The diagonal blocks Lambda_ai = diag((grad lambda_i)_a), with the values of
        # each cell repeated on all its degrees of freedom of the order k - 1
        num_low = len(pg.BernsteinBasis(sd.dim, low_order).multi_indices)
        gradients = np.tile(gradients, num_low)
        blocks = [
            [sps.diags_array(gradients[a, i]) for i in range(sd.dim + 1)]
            for a in range(sd.dim)
        ]
        return sps.block_array(blocks).tocsc()

    def compute_grad_lambda(self, sd: pg.Grid) -> np.ndarray:
        r"""
        Computes the gradients of the barycentric coordinates on each cell. On a cell
        K, the gradient of :math:`\lambda_i` is normal to the face f opposite to the
        vertex :math:`x_i`,

        .. math::

            \nabla \lambda_i = -\frac{s_{fK} \, n_f}{d \, |K|},

        with :math:`n_f` the normal of f scaled by its area and :math:`s_{fK}` its
        orientation in K, so that :math:`s_{fK} \, n_f` points out of K.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            np.ndarray: The gradients, gradients[a, i, c] for the component a in the
            plane or the line of the grid, the vertex i, and the cell c.
        """
        # Each face f of each cell c, with the node of c opposite to f. The node 0 is
        # an entry equal to zero, which sps.find would drop
        opposite_nodes = sd.compute_opposite_nodes().tocoo()
        faces, cells = opposite_nodes.row, opposite_nodes.col

        # The dof i * nc + c of the opposite node, the vertex i of c
        vertex_dofs = self.get_vertex_dof_lookup_array(sd)[opposite_nodes.data, cells]

        # The outward normals of the faces, in the plane of the grid
        orientations = sd.cell_faces[faces, cells]
        normals = sd.rotation_matrix @ (sd.face_normals[:, faces] * orientations)

        # The gradients, one column per vertex dof, i.e. per vertex i and cell c
        gradients = np.zeros((sd.dim, (sd.dim + 1) * sd.num_cells))
        gradients[:, vertex_dofs] = -normals / (sd.dim * sd.cell_volumes[cells])
        return gradients.reshape((sd.dim, sd.dim + 1, sd.num_cells))

    def assemble_stiff_matrix(
        self, sd: pg.Grid, _data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the stiffness matrix for the given grid, representing the bilinear
        form :math:`(K \nabla u, \nabla v)_\Omega` for
        :math:`u,v \in \mathbb{P}_k(\Omega)` and :math:`K` a scalar.

        For piecewise polynomials, the stiffness matrix is the zero matrix since the
        differential operator is trivial.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Additional data for the assembly process.

        Returns:
            sps.csc_array: The assembled stiffness matrix.
        """
        return sps.csc_array((self.ndof(sd), self.ndof(sd)))

    def assemble_nat_bc(
        self,
        sd: pg.Grid,
        _func: Callable[[np.ndarray], np.ndarray],
        _b_faces: np.ndarray,
    ) -> np.ndarray:
        r"""
        Assembles the natural boundary condition vector, equal to zero.

        For piecewise polynomials, the natural boundary condition is zero since these
        are discontinuous functions with no boundary trace.

        Args:
            sd (pg.Grid): The grid.
            func (Callable[[np.ndarray], np.ndarray]): The function defining the
                 natural boundary condition.
            b_faces (np.ndarray): The boundary faces, as a boolean mask or as indices.

        Returns:
            np.ndarray: The assembled natural boundary condition vector.
        """
        return np.zeros(self.ndof(sd))

    def get_range_discr_class(self, dim: int) -> Type[pg.Discretization]:
        r"""
        Returns the range discretization class for the given dimension.

        Args:
            dim (int): The dimension of the range space.

        Raises:
            NotImplementedError: There is no zero discretization available in PyGeoN.
        """
        raise NotImplementedError("There's no zero discretization in PyGeoN (yet)")

    def eval_local_basis_at_pts(self, dim: int, points: np.ndarray) -> np.ndarray:
        r"""
        Evaluates the local basis functions, i.e. the Lagrange basis of the degrees of
        freedom, at points of a d-simplex.

        Args:
            dim (int): The dimension of the simplex.
            points (np.ndarray): The barycentric coordinates of the points, one
                point per column.

        Returns:
            np.ndarray: The values, one row per point and one column per basis
            function.
        """
        # The Bernstein polynomials at the points, times the Bernstein coefficients of
        # the Lagrange basis functions
        self_bern = pg.BernsteinBasis(dim, self.poly_order)
        return self_bern.eval_at_pts(points) @ self_bern.from_lagrange()

    def assemble_local_mass(self, dim: int) -> np.ndarray:
        r"""
        Computes the local mass matrix :math:`(\varphi_i, \varphi_j)_S` for
        :math:`\varphi_i, \varphi_j` being the local basis functions of the
        piecewise polynomials on a d-simplex :math:`S` with measure 1, exactly. The
        mass matrix :math:`M^B` of the Bernstein basis, see
        :meth:`pg.BernsteinBasis.assemble_mass_matrix`, is a bilinear form, so that
        it changes to the Lagrange basis on both sides,

        .. math::

            M = V_k^{-\top} M^B V_k^{-1}.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            np.ndarray: Local mass matrix for piecewise polynomials.
        """
        self_bern = pg.BernsteinBasis(dim, self.poly_order)
        # From the Lagrange to the Bernstein coefficients, for the trial and the test
        # functions
        from_lagrange = self_bern.from_lagrange()
        return from_lagrange.T @ self_bern.assemble_mass_matrix() @ from_lagrange

    def assemble_local_lumped_mass(self, dim: int) -> np.ndarray:
        r"""
        Computes the local lumped mass matrix for piecewise polynomials, the
        approximation of the form :math:`(\varphi_i, \varphi_j)_S` by the quadrature
        rule of :meth:`get_lumping_quadrature`, with :math:`\varphi_i, \varphi_j` the
        local basis functions on a d-simplex :math:`S` with measure 1,

        .. math::

            L_{ij} = \sum_q w_q \varphi_i(\mu_q) \varphi_j(\mu_q),

        with the values of the basis functions at the points :math:`\mu_q` given by
        the Bernstein polynomials there, :math:`B_k(\mu) V_k^{-1}`, see
        :meth:`eval_local_basis_at_pts`.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            np.ndarray: Local lumped mass matrix for piecewise polynomials.
        """
        points, weights = self.get_lumping_quadrature(dim)
        values = self.eval_local_basis_at_pts(dim, points)

        return values.T @ (weights[:, None] * values)

    def get_lumping_quadrature(self, dim: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns the quadrature rule of the lumped mass matrix on a d-simplex with
        measure 1.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            tuple[np.ndarray, np.ndarray]: The points in barycentric coordinates, one
            per column, and their weights.

        Raises:
            NotImplementedError: The rule is provided only for the orders 0, 1, and 2,
                by their classes.
        """
        raise NotImplementedError(
            f"No lumped mass for the piecewise polynomials of order {self.poly_order}"
        )

    def proj_to_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Construct the matrix for projecting a piecewise function to a piecewise
        polynomial function. The (identity) projection operator :math:`\Pi` takes a
        function from :math:`\mathbb{P}_k(\Omega)` and maps it to a piecewise
        polynomial function in :math:`\mathbb{P}_k(\Omega)`.

        Args:
            sd (pg.Grid): The grid on which to construct the matrix.

        Returns:
            sps.csc_array: The matrix representing the projection.
        """
        return sps.eye_array(self.ndof(sd)).tocsc()

    def proj_to_lower_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Projects the discretization to -1 order discretization. The projection operator
        :math:`\Pi` takes a function from :math:`\mathbb{P}_k(\Omega)` and maps it
        to a piecewise polynomial function of lower order in
        :math:`\mathbb{P}_{k-1}(\Omega)`, as the L2 projection on each cell.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The projection matrix.

        Raises:
            ValueError: For the piecewise constants, of the lowest order.
        """
        k, dim = self.poly_order, sd.dim
        if k == 0:
            raise ValueError("No order below the piecewise constants")

        # The L2 projection on the Bernstein basis of order k - 1, the same on every
        # cell, since the cell volume cancels out of the inner products
        self_bern = pg.BernsteinBasis(dim, k)
        low_bern = pg.BernsteinBasis(dim, k - 1)
        projection = low_bern.assemble_l2_projection(self_bern)

        # From the Lagrange to the Bernstein coefficients of order k, the projection,
        # and back to the Lagrange coefficients of order k - 1
        local = low_bern.to_lagrange() @ projection @ self_bern.from_lagrange()

        # From the degrees of freedom of the order k to the ones of the order k - 1
        scaling = self.dof_scaling(sd, k - 1) / self.dof_scaling(sd, k)
        return self._assemble_from_local(local, scaling)

    def proj_to_higher_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Projects the discretization to +1 order discretization. The projection operator
        :math:`\Pi` takes a function from :math:`\mathbb{P}_k(\Omega)` and maps it
        to a piecewise polynomial function of higher order in
        :math:`\mathbb{P}_{k+1}(\Omega)`, exactly, i.e. it is the inclusion.

        A polynomial of order k is also one of order k + 1, whose degrees of freedom
        are its values at the points :math:`\lambda_\beta` of order k + 1. From the
        degrees of freedom of order k, the Bernstein coefficients are
        :math:`V_k^{-1} u`, and the values follow from the Bernstein polynomials
        :math:`B_k` at those points, see :meth:`eval_local_basis_at_pts`, the same on
        every cell,

        .. math::

            \Pi = B_k(\lambda_\beta) V_k^{-1}.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The projection matrix.
        """
        k, dim = self.poly_order, sd.dim
        high_bern = pg.BernsteinBasis(dim, k + 1)
        values_at_high = self.eval_local_basis_at_pts(dim, high_bern.lagrange_points())

        # From the degrees of freedom of the order k to the ones of the order k + 1
        scaling = self.dof_scaling(sd, k + 1) / self.dof_scaling(sd, k)
        return self._assemble_from_local(values_at_high, scaling)

    def eval_at_cell_centers(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the matrix for evaluating the discretization at the cell centers.
        The cell center of a simplex is its barycenter, the same point
        :math:`\lambda_c = (1, \dots, 1) / (d + 1)` in barycentric coordinates on
        every cell. As in :meth:`proj_to_higher_PwPolynomials`, the values there
        follow from the Bernstein coefficients :math:`V_k^{-1} u` and the Bernstein
        polynomials at :math:`\lambda_c`, the same on every cell, see
        :meth:`eval_local_basis_at_pts`,

        .. math::

            B_k(\lambda_c) V_k^{-1}.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The evaluation matrix.
        """
        barycenter = np.full((sd.dim + 1, 1), 1 / (sd.dim + 1))
        values_at_center = self.eval_local_basis_at_pts(sd.dim, barycenter)

        return self._assemble_from_local(values_at_center, np.ones(sd.num_cells))

    def interpolate(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        r"""
        Interpolates a function onto the finite element space through its values at
        points inside each cell K, so that a function discontinuous across the cells
        is sampled on a single side, in three steps:

        1. The points are the Lagrange points shrunk toward the
           barycenter :math:`\lambda_c = (1, \dots, 1) / (d + 1)`, in barycentric
           coordinates,

           .. math::

               \mu_\alpha = \lambda_c + s \left( \frac{\alpha}{k} - \lambda_c
               \right), \qquad s = \frac{1}{\sqrt{d + 2}}.

           They are unisolvent for :math:`\mathbb{P}_k` as the Lagrange points,
           since they are the Lagrange points scaled toward the barycenter, and, for
           k = 1, they are the Gauss points of a quadrature rule of order 2.

        2. The function is evaluated at the points of each cell,
           :math:`x_K(\mu) = \sum_i \mu_i x_{K, i}`, with :math:`x_{K, i}` the
           vertices of K in the order of ``cell_nodes()``.

        3. The interpolant is the polynomial with these values: its degrees of
           freedom u solve :math:`B_k(\mu) V_k^{-1} u = f(x_K(\mu))`, with the
           values of the basis at the points of :meth:`eval_local_basis_at_pts`, so
           that

           .. math::

               u_K = \left( B_k(\mu) V_k^{-1} \right)^{-1} f(x_K(\mu)),

           with the same local matrix on every cell.

        It is exact for the polynomials of order k.

        Args:
            sd (pg.Grid): The grid.
            func (Callable): A function that returns the function values at
                coordinates.

        Returns:
            np.ndarray: The values of the degrees of freedom.
        """
        dim = sd.dim
        self_bern = pg.BernsteinBasis(dim, self.poly_order)

        # The points inside the simplex, in barycentric coordinates
        center = 1 / (dim + 1)
        points = center + (self_bern.lagrange_points() - center) / np.sqrt(dim + 2)

        # Their coordinates in each cell, ordered as the dofs, with the cells running
        # faster, and the values of f there, (num points, num_cells). With optimize,
        # einsum computes the products with a matrix product, much faster
        cell_nodes = sd.cell_nodes().indices.reshape((sd.num_cells, dim + 1))
        coords = np.einsum(
            "ip,xci->xpc", points, sd.nodes[:, cell_nodes], optimize=True
        )
        values = self.eval_func_at_coords(func, coords.reshape((3, -1)))
        values = values.reshape((-1, sd.num_cells))

        # From the values at the points to the ones at the Lagrange points
        values_to_dofs = np.linalg.inv(self.eval_local_basis_at_pts(dim, points))
        return (values_to_dofs @ values).ravel()


class PwConstants(PwPolynomials):
    r"""
    Class implementing the finite element discretization for piecewise polynomials of
    lowest order :math:`\mathbb{P}_0(\Omega) \subset L^2(\Omega)`, for a generic
    domain :math:`\Omega \subset \mathbb{R}^d`.

    Each degree of freedom is the integral over the cell.
    """

    poly_order = 0
    """Polynomial degree of the basis functions"""

    defined_on_dim = np.array([True, True, True, True])
    """Defined also on the point grid"""

    def get_lumping_quadrature(self, dim: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns the quadrature rule of the lumped mass matrix: the barycenter with
        the weight 1, so that the lumped mass matrix coincides with the mass matrix,
        since P0 has one dof per cell.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            tuple[np.ndarray, np.ndarray]: The points in barycentric coordinates, one
            per column, and their weights.
        """
        return np.full((dim + 1, 1), 1 / (dim + 1)), np.ones(1)

    def assemble_broken_grad_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the broken (element-wise) gradient matrix for the given grid,
        which is zero for the piecewise constants.

        The broken gradient :math:`\nabla_h` maps from :class:`pg.PwConstants` to
        zero, with the shape of a map to the dim components of
        :class:`pg.VecPwConstants`, as for the other orders.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The assembled broken gradient matrix.
        """
        ndof = self.ndof(sd)
        return sps.csc_array((sd.dim * ndof, ndof))

    def eval_at_cell_centers(self, sd: pg.Grid) -> sps.csc_array:
        """
        Assembles the matrix for evaluating the discretization at the cell centers:
        the value of each cell, i.e. its degree of freedom, the integral on the cell,
        divided by the cell volume. It holds on any grid, also not simplicial.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The evaluation matrix.
        """
        return sps.csc_array(sps.diags_array(1 / sd.cell_volumes))

    def interpolate(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        r"""
        Interpolates a function onto the finite element space, through its value at
        the cell center times the cell volume, :math:`u_K = f(x_K) |K|`. It holds on
        any grid, also not simplicial.

        Args:
            sd (pg.Grid): The grid.
            func (Callable): A function that returns the function values at
                coordinates.

        Returns:
            np.ndarray: The values of the degrees of freedom.
        """
        return self.eval_func_at_coords(func, sd.cell_centers) * sd.cell_volumes


class PwLinears(PwPolynomials):
    r"""
    Class implementing the finite element discretization for piecewise polynomials of
    order 1 :math:`\mathbb{P}_1(\Omega) \subset L^2(\Omega)`, for a generic
    domain :math:`\Omega \subset \mathbb{R}^d`.
    """

    poly_order = 1
    """Polynomial degree of the basis functions"""

    def get_lumping_quadrature(self, dim: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns the quadrature rule of the lumped mass matrix: the vertices with the
        weight 1 / (dim + 1) each, so that the lumped mass matrix is diagonal.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            tuple[np.ndarray, np.ndarray]: The points in barycentric coordinates, one
            per column, and their weights.
        """
        return np.eye(dim + 1), np.full(dim + 1, 1 / (dim + 1))

    def assemble_partial_lambda(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the derivatives :math:`\partial u / \partial \lambda_i` in the
        barycentric coordinates, from :math:`\mathbb{P}_1(\Omega)` to
        :math:`[\mathbb{P}_0(\Omega)]^{d + 1}`. Since the degrees of freedom are the
        values at the vertices, :math:`u = \sum_i u_i \lambda_i` on each cell and the
        derivative in :math:`\lambda_i` is the dof of the vertex i: the derivatives
        are the identity.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The identity, of size ndof.
        """
        return sps.eye_array(self.ndof(sd)).tocsc()


class PwQuadratics(PwPolynomials):
    r"""
    Class implementing the finite element discretization for piecewise polynomials of
    order 2 :math:`\mathbb{P}_2(\Omega) \subset L^2(\Omega)`, for a generic
    domain :math:`\Omega \subset \mathbb{R}^d`.
    """

    poly_order = 2
    """Polynomial degree of the basis functions"""

    def get_local_edge_nodes(self, dim: int) -> np.ndarray:
        """
        Lists the local edge-node connectivity in the cell: the pairs of local nodes,
        in lexicographic order, read from the multi-indices of the local degrees of
        freedom of the edges, see :meth:`pg.BernsteinBasis.compute_multi_indices`.

        Args:
            dim (int): Dimension.

        Returns:
            np.ndarray: Row i contains the local indices of the nodes connected to the
            edge with local index i, in lexicographic order (0, 1), (0, 2), ...,
            (dim - 1, dim).
        """
        # The multi-indices of the edges follow the ones of the dim + 1 vertices, and
        # their nonzero entries are the two vertices of the edge
        multi_indices = pg.BernsteinBasis(dim, self.poly_order).multi_indices
        edge_alphas = multi_indices[dim + 1 :]
        return np.nonzero(edge_alphas)[1].reshape((-1, 2))

    def get_lumping_quadrature(self, dim: int) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Returns the quadrature rule of the lumped mass matrix: the vertices with the
        weight :math:`1 / ((d + 1)(d + 2))` each and the barycenter with the weight
        :math:`(d + 1) / (d + 2)`. At the vertices only the basis function of the
        vertex is not zero, so that their part of the lumped mass matrix is diagonal.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            tuple[np.ndarray, np.ndarray]: The points in barycentric coordinates, one
            per column, and their weights.
        """
        barycenter = np.full((dim + 1, 1), 1 / (dim + 1))
        points = np.hstack((np.eye(dim + 1), barycenter))
        vertex_weight = 1 / ((dim + 1) * (dim + 2))
        weights = np.append(np.full(dim + 1, vertex_weight), (dim + 1) / (dim + 2))
        return points, weights
