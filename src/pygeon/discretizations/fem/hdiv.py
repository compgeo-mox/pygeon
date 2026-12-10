"""Module for the discretizations of the H(div) space."""

from typing import Callable, Tuple, Type, cast

import numpy as np
import scipy.sparse as sps

import pygeon as pg
from pygeon.utils.weak_cache import weak_cache


class HDiv(pg.Discretization):
    r"""
    Abstract class collecting the features shared by the H(div)-conforming finite
    element discretizations :math:`V_h \subset H(\mathrm{div}, \Omega)`, for a
    generic domain :math:`\Omega \subset \mathbb{R}^d`: their functions are
    vector piecewise polynomials of order k, given by ``poly_order``, and their
    divergence is a piecewise polynomial of order k - 1.
    """

    tensor_order = pg.VECTOR
    """Vector-valued discretization"""

    def get_range_discr_class(self, _dim: int) -> Type[pg.Discretization]:
        """
        Returns the range discretization class of the divergence, the piecewise
        polynomials of order k - 1.

        Args:
            dim (int): The dimension of the range space.

        Returns:
            Type[pg.Discretization]: The range discretization class.
        """
        return self.get_PwPolynomials(self.poly_order - 1, pg.SCALAR)

    def assemble_adv_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles and returns the advection matrix for the H(div)-conforming finite
        elements, which is given by
        :math:`(K^{-1}\boldsymbol{\beta} \cdot \boldsymbol{u}, v)_\Omega`, for
        :math:`\boldsymbol{u}` in the space and :math:`v` in the piecewise
        polynomials of order k - 1, the range of the divergence.

        The data dictionary contains the vector field :math:`\boldsymbol{\beta}`,
        accessible via pg.VECTOR_FIELD, and the second-order tensor :math:`K^{-1}`,
        accessible via pg.SECOND_ORDER_TENSOR, both constant per cell and given in the
        ambient coordinates. If not provided, :math:`\boldsymbol{\beta}` defaults to
        :math:`(0, 0, 0)`, and :math:`K^{-1}` defaults to the identity tensor. The
        weight :math:`K^{-1} \boldsymbol{\beta}` is computed in the ambient
        coordinates, and on grids of dimension lower than 3 its dot product with
        :math:`\boldsymbol{u}`, tangent to the grid, takes its component
        :math:`P K^{-1} \boldsymbol{\beta}`, with :math:`P` the projection on the
        plane or the line of the grid.

        Since the weight :math:`K^{-1} \boldsymbol{\beta}` is constant on each cell,
        :math:`K^{-1} \boldsymbol{\beta} \cdot \boldsymbol{u}` is a piecewise
        polynomial of order k, and the matrix is the composition

        .. math::

            A = I_{k-1 \to k}^\top M_k W \Pi,

        with :math:`\Pi` the projection to the vector piecewise polynomials of order k,
        W the dot product with the weight of
        :meth:`pg.VecPwPolynomials.assemble_dot_product`, to the piecewise polynomials
        of order k, :math:`M_k` the mass matrix of the latter, and
        :math:`I_{k-1 \to k}` the inclusion of the piecewise polynomials of order
        k - 1 in the order k, for the test with v.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional data for scaling, in particular
                pg.SECOND_ORDER_TENSOR (inverse diffusion or permeability
                tensor) and pg.VECTOR_FIELD (advection velocity field).

        Returns:
            sps.csc_array: The advection matrix obtained from the discretization.
        """
        # Retrieve the tensor, of shape (3, 3, num_cells), and the vector field, of
        # shape (3, num_cells), in the ambient coordinates
        inv_K = pg.get_cell_data(
            sd, data, self.keyword, pg.SECOND_ORDER_TENSOR, pg.MATRIX
        ).values
        V = pg.get_cell_data(sd, data, self.keyword, pg.VECTOR_FIELD, pg.VECTOR)

        # The weight K^{-1} beta on each cell, in the ambient coordinates. The dot
        # product with u rotates it to the plane or the line of the grid
        W = np.einsum("ijc,jc->ic", inv_K, V)

        # The dot product of u, in the vector piecewise polynomials of order k, with
        # the weight, in the piecewise polynomials of order k
        vec_high = self.get_PwPolynomials(self.poly_order, pg.VECTOR)()
        dot = cast(pg.VecPwPolynomials, vec_high).assemble_dot_product(sd, W)
        proj = self.proj_to_PwPolynomials(sd)

        # Tested with v in the range of the divergence, the piecewise polynomials of
        # order k - 1, through their inclusion in the order k and its mass matrix
        low = cast(pg.PwPolynomials, self.get_range_discr_class(sd.dim)())
        high = self.get_PwPolynomials(self.poly_order, pg.SCALAR)()
        incl = low.proj_to_higher_PwPolynomials(sd)
        mass = high.assemble_mass_matrix(sd)
        adv = incl.T @ mass @ dot @ proj

        return pg.drop_small_entries(sps.csc_array(adv))


class RT0(HDiv):
    r"""
    Class implementing the finite element discretization for Raviart-Thomas (RT)
    elements of lowest order :math:`\mathbb{RT}_0(\Omega) \subset H_{div}(\Omega)`,
    for a generic domain :math:`\Omega \subset \mathbb{R}^d`.

    Each degree of freedom is the integral over a mesh face.

    The implementation of this class is inspired by the RT0 class in PorePy.
    """

    poly_order = 1
    """Polynomial degree of the basis functions"""

    dims = (0, 1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def ndof_per_entity(self, dim: int) -> np.ndarray:
        """
        Returns the number of degrees of freedom per geometric entity, ordered by
        the dimension of the entity as [0, 1, 2, 3].
        In this case, one degree of freedom per face.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            np.ndarray: The number of degrees of freedom per entity.
        """
        return np.roll([1, 0, 0, 0], dim - 1)  # faces

    def assemble_lumped_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the lumped mass matrix :math:`L` such that :math:`B^T L^{-1} B`
        is a TPFA method.

        The lumped matrix is a diagonal approximation of the mass matrix
        :math:`(K^{-1} u, v)_\Omega` for :math:`u, v \in \mathbb{RT}_0(\Omega)`.

        The entries of :math:`L` are given by
        :math:`L_{ff} = \frac{h_{f,\perp}}{|f|}` where :math:`h_{f,\perp}` is the
        sum, over the cells of the face :math:`f`, of :math:`d^T K^{-1} d / |d|`, with
        :math:`d` the vector from the cell center to the face center.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional dictionary with physical parameters for
                scaling. In particular the pg.SECOND_ORDER_TENSOR that is the inverse of
                the diffusion tensor (permeability for porous media).

        Returns:
            sps.csc_array: The lumped mass matrix.
        """
        inv_K = pg.get_cell_data(
            sd, data, self.keyword, pg.SECOND_ORDER_TENSOR, pg.MATRIX
        )

        h_perp = np.zeros(sd.num_faces)
        faces, cells, _ = sps.find(sd.cell_faces)
        for face, cell in zip(faces, cells):
            dist = sd.face_centers[:, face] - sd.cell_centers[:, cell]
            h_perp_loc = dist.T @ inv_K.values[:, :, cell] @ dist
            norm_dist = np.linalg.norm(dist)
            h_perp[face] += h_perp_loc / norm_dist if norm_dist else 0

        return sps.diags_array(h_perp / sd.face_areas).tocsc()

    def assemble_diff_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the matrix corresponding to the differential operator.

        The divergence operator :math:`\nabla \cdot` maps from :class:`pg.RT0`
        (H(div), one dof per face) to :class:`pg.PwConstants` (L2, one
        dof per cell).

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The differential matrix.
        """
        return sps.csc_array(sd.cell_faces.T)

    def interpolate(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Interpolates a function onto the finite element space: each degree of
        freedom is the normal component at the face center times the face area.

        Args:
            sd (pg.Grid): The grid.
            func (Callable[[np.ndarray], np.ndarray]): A function that returns the
                function values at coordinates.

        Returns:
            np.ndarray: The values of the degrees of freedom.
        """
        func_vals = self.eval_func_at_coords(func, sd.face_centers)
        vals = (func_vals * sd.face_normals).sum(axis=0)

        return vals

    def assemble_nat_bc(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray], b_faces: np.ndarray
    ) -> np.ndarray:
        r"""
        Assembles the natural boundary condition term
        :math:`(u \cdot n, g)_{\partial\Omega}`, where :math:`u \in \mathbb{RT}_0`
        and :math:`g` is the prescribed datum, evaluated at the face centers.

        Args:
            sd (pg.Grid): The grid.
            func (Callable[[np.ndarray], np.ndarray]): The function that defines
                the natural boundary condition.
            b_faces (np.ndarray): The boundary faces, as a boolean mask or as indices.

        Returns:
            np.ndarray: The assembled natural boundary condition term.
        """
        if b_faces.dtype == "bool":
            b_faces = np.where(b_faces)[0]

        vals = np.zeros(self.ndof(sd))

        signs = sd.cell_faces.sum(axis=1)
        func_vals = self.eval_func_at_coords(
            func, sd.face_centers[:, b_faces], pg.SCALAR
        )
        vals[b_faces] = signs[b_faces] * func_vals

        return vals

    def proj_to_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Constructs the projection matrix to the VecPwLinears space. The projection
        operator :math:`\Pi` takes a function from :class:`pg.RT0` and
        maps it to a piecewise linear function in :class:`pg.VecPwLinears`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: A sparse array in CSC format representing the projection from
            the current space to VecPwLinears.
        """
        bdm1 = pg.BDM1(self.keyword)
        proj_to_bdm1 = bdm1.proj_from_RT0(sd)
        proj_to_poly = bdm1.proj_to_PwPolynomials(sd)
        return proj_to_poly @ proj_to_bdm1


class BDM1(HDiv):
    r"""
    Class implementing the finite element discretization for Brezzi-Douglas-Marini (BDM)
    elements of lowest order :math:`\mathbb{BDM}_1(\Omega) \subset H_{div}(\Omega)`,
    for a generic domain :math:`\Omega \subset \mathbb{R}^d`.
    """

    poly_order = 1
    """Polynomial degree of the basis functions"""

    dims = (1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def ndof_per_entity(self, dim: int) -> np.ndarray:
        """
        Returns the number of degrees of freedom per geometric entity, ordered by
        the dimension of the entity as [0, 1, 2, 3].
        In this case, dim degrees of freedom per face.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            np.ndarray: The number of degrees of freedom per entity.
        """
        return dim * np.roll([1, 0, 0, 0], dim - 1)  # faces

    def proj_to_RT0(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Project the function space to the lowest order Raviart-Thomas (RT0) space.
        The projection operator :math:`\Pi` takes a function from
        :class:`pg.BDM1` and maps it to a function in
        :class:`pg.RT0`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The projection matrix to the RT0 space.
        """
        proj = sps.hstack([sps.eye_array(sd.num_faces)] * sd.dim) / sd.dim
        return proj.tocsc()

    def proj_from_RT0(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Include the RT0 finite element space in the BDM1 one.
        The projection operator :math:`\Pi` takes a function from
        :class:`pg.RT0` and maps it to a function in
        :class:`pg.BDM1`.

        Args:
            sd (pg.Grid): The grid on which the projection is performed.

        Returns:
            sps.csc_array: The projection matrix.
        """
        return sps.vstack([sps.eye_array(sd.num_faces)] * sd.dim).tocsc()

    def assemble_diff_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the matrix corresponding to the differential operator.

        The divergence operator :math:`\nabla \cdot` maps from :class:`pg.BDM1`
        (H(div), :math:`d` dofs per face) to :class:`pg.PwConstants`
        (L2, one dof per cell).

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The differential matrix.
        """
        rt0 = pg.RT0(self.keyword)
        RT0_diff = rt0.assemble_diff_matrix(sd)

        proj_to_rt0 = self.proj_to_RT0(sd)
        return RT0_diff @ proj_to_rt0

    def interpolate(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Interpolates a given function onto the finite element space: the degrees of
        freedom of each face are the normal components at its nodes times the face
        area.

        Args:
            sd (pg.Grid): The grid on which to interpolate the function.
            func (Callable[[np.ndarray], np.ndarray]): The function to be interpolated.

        Returns:
            np.ndarray: The values of the degrees of freedom.
        """
        loc_nodes = np.reshape(sd.face_nodes.indices, (sd.num_faces, -1))
        coords = sd.nodes[:, loc_nodes.ravel(order="F")]
        func_vals = self.eval_func_at_coords(func, coords)

        normals = np.tile(sd.face_normals, sd.dim)
        vals = (func_vals * normals).sum(axis=0)

        return vals

    def assemble_nat_bc(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray], b_faces: np.ndarray
    ) -> np.ndarray:
        r"""
        Assembles the natural boundary condition term
        :math:`(q \cdot n, g)_{\partial\Omega}`, where
        :math:`q \in \mathbb{BDM}_1(\Omega)` and :math:`g` is the prescribed datum.

        Args:
            sd (pg.Grid): The grid.
            func (Callable[[np.ndarray], np.ndarray]): The function that defines
                the natural boundary condition.
            b_faces (np.ndarray): The boundary faces, as a boolean mask or as indices.

        Returns:
            np.ndarray: The assembled natural boundary condition term.
        """
        if b_faces.dtype == "bool":
            b_faces = np.where(b_faces)[0]

        p1 = pg.PwLinears(self.keyword)
        local_mass = p1.assemble_local_mass(sd.dim - 1)

        signs = sd.cell_faces.sum(axis=1)

        fn_bdry = sd.face_nodes[:, b_faces]
        func_vals = self.eval_func_at_coords(
            func, sd.nodes[:, fn_bdry.indices], pg.SCALAR
        )
        func_vals = func_vals.reshape((-1, b_faces.size), order="F")

        face_vals = signs[b_faces] * (local_mass @ func_vals)
        indices = b_faces + sd.num_faces * np.arange(sd.dim)[:, None]

        vals = np.bincount(indices.ravel(), face_vals.ravel(), self.ndof(sd))

        return vals

    def proj_to_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Constructs the projection matrix from the current finite element space to the
        VecPwLinears space. The projection operator :math:`\Pi` takes a function from
        :class:`pg.BDM1` and maps it to a piecewise linear function in
        :class:`pg.VecPwLinears`.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: A sparse array in CSC format representing the projection from
            the current space to VecPwLinears.
        """
        # Each contribution to the matrix corresponds to a (cell, face, node) triplet.
        # To avoid for-loops, we generate arrays with the relevant cell/face/node
        # indices.

        # We first extract the connected cell-face pairs.
        faces, cells, orien = sps.find(sd.cell_faces)

        # The first index array contains the node indices, ordered as:
        # [nodes of face_1, nodes of face_2, ...]
        fn = np.reshape(sd.face_nodes.indices, (sd.num_faces, -1))
        nodes = fn[faces].ravel()

        # The corresponding BDM1 dof indices form the column indices.
        dofs_at_face = np.reshape(np.arange(self.ndof(sd)), (sd.num_faces, -1), "F")
        cols_J = dofs_at_face[faces].ravel()
        cols_J = np.tile(cols_J, sd.dim)

        # Each cell-face pair appears once per node of the face, which means dim times.
        faces = np.repeat(faces, sd.dim)
        cells = np.repeat(cells, sd.dim)
        orien = np.repeat(orien, sd.dim)

        # To compute the values of the basis functions, we need to know the opposite
        # node index.
        opposite_nodes = sd.compute_opposite_nodes()
        oppos = opposite_nodes[faces, cells]

        # If the mesh is tilted, then the coordinates of the nodes need to be mapped
        coords = sd.rotation_matrix @ sd.nodes

        # We avoid inner products by using the identity:
        # tangent @ normal = dim * cell_volume * orientation
        tangents = coords[:, nodes] - coords[:, oppos]
        vals = tangents / (orien * sd.cell_volumes[cells] * sd.dim)
        data_IJ = vals.ravel()

        # Finally, we find the corresponding dof in p1 by generating a lookup matrix
        # that satisfies p1_lookup[node, cell] = dof_index at (node, cell)
        p1_lookup = pg.PwLinears().get_dof_lookup_array(sd)

        # The vector-valued analogue has sd.dim rows
        p1_dofs = p1_lookup[nodes, cells] + p1_lookup.nnz * np.arange(sd.dim)[:, None]
        rows_I = p1_dofs.ravel()

        # The components that vanish, e.g. on Cartesian-like grids, are not stored
        proj = sps.csc_array((data_IJ, (rows_I, cols_J)))
        return pg.drop_small_entries(proj)


class RT1(HDiv):
    r"""
    Class implementing the finite element discretization for Raviart-Thomas (RT)
    elements of order 1 :math:`\mathbb{RT}_1(\Omega) \subset H_{div}(\Omega)`,
    for a generic domain :math:`\Omega \subset \mathbb{R}^d`.
    """

    poly_order = 2
    """Polynomial degree of the basis functions"""

    dims = (1, 2, 3)
    """Dimensions of the grids on which the discretization is defined"""

    def ndof_per_entity(self, dim: int) -> np.ndarray:
        """
        Returns the number of degrees of freedom per geometric entity, ordered by
        the dimension of the entity as [0, 1, 2, 3].
        In this case, dim degrees of freedom per face and per cell.

        Args:
            dim (int): The dimension of the grid.

        Returns:
            np.ndarray: The number of degrees of freedom per entity.
        """
        return dim * np.roll([1, 1, 0, 0], dim - 1)  # faces and cells

    def local_dofs_of_cell(
        self, sd: pg.Grid, faces_loc: np.ndarray, c: int
    ) -> np.ndarray:
        """
        Compute the local degrees of freedom (DOFs) indices for a cell.

        Args:
            sd (pg.Grid): The grid.
            faces_loc (np.ndarray): Array of local face indices for the cell.
            c (int): Cell index.

        Returns:
            np.ndarray: Array of local DOF indices associated with the cell.
        """
        loc_face = np.tile(faces_loc, sd.dim)
        loc_face += np.repeat(np.arange(sd.dim), sd.dim + 1) * sd.num_faces
        loc_cell = sd.dim * sd.num_faces + sd.num_cells * np.arange(sd.dim) + c

        return np.hstack((loc_face, loc_cell))

    def reorder_faces(
        self, cell_faces: sps.csc_array, opposite_nodes: sps.csc_array, cell: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Reorders the local nodes, faces, and corresponding cell-face orientations.

        Args:
            cell_faces (sps.csc_array): Cell-face connectivity of the grid.
            opposite_nodes (sps.csc_array): Opposite nodes for each face.
            cell (int): Cell index.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: The reordered local node
            indices, local face indices, and cell-face orientation signs.
        """
        # For the current cell retrieve its faces
        loc = slice(cell_faces.indptr[cell], cell_faces.indptr[cell + 1])
        faces_loc = cell_faces.indices[loc]
        signs_loc = cell_faces.data[loc]
        opposites_loc = opposite_nodes.data[loc]

        # Sort the nodes in ascending order
        nodes_loc = np.sort(opposites_loc)

        # Reorder the faces so that
        # - face_0 is (0, 1) and opposite node 2
        # - face_1 is (0, 2) and opposite node 1
        # - face_2 is (1, 2) and opposite node 0
        # I.e. the faces are reordered so that
        # the opposite node indices are descending
        sorter = np.argsort(opposites_loc)[::-1]
        faces_loc = faces_loc[sorter]
        signs_loc = signs_loc[sorter]

        return nodes_loc, faces_loc, signs_loc

    def eval_basis_functions(
        self, coords_loc: np.ndarray, signs_loc: np.ndarray, volume: float
    ) -> np.ndarray:
        """
        Evaluates the basis functions at the nodes and at the edge midpoints of a
        cell, with the components in the plane or the line of the grid.

        Args:
            coords_loc (np.ndarray): Coordinates of the nodes of the cell in the plane
                or the line of the grid, ``sd.rotation_matrix @ sd.nodes``, of shape
                (dim, dim + 1).
            signs_loc (np.ndarray): Cell-face orientation signs.
            volume (float): Cell volume.

        Returns:
            np.ndarray: An array Psi in which [i, dim*j : dim*(j + 1)] contains the
            values of basis function phi_i at evaluation point j
        """
        dim = coords_loc.shape[0]

        # We assign each basis function to a node opposite a face (opp_node)
        # and the node at which the dof is located (loc_node)
        opp_nodes = np.tile(np.arange(dim + 1), dim)[::-1]
        loc_nodes = np.repeat(np.arange(dim + 1), dim)
        signs = np.tile(signs_loc, dim)

        # Compute the tangent in the plane of the grid by taking local indices
        tangent = lambda i, j: coords_loc[:, j] - coords_loc[:, i]

        # Helper functions psi_k as outlined in the notes in docs/reports/RT1.md
        edge_nodes = pg.PwQuadratics().get_local_edge_nodes(dim)
        n_edges = edge_nodes.shape[0]

        node_edges = np.array([np.nonzero(edge_nodes == n)[0] for n in range(dim + 1)])

        psi_nodes = np.zeros((dim + 1, dim * (dim + 1)))
        psi_edges = np.zeros((dim + 1, dim * n_edges))

        for edge, (i, j) in enumerate(edge_nodes):
            psi_edges[i, dim * edge : dim * (edge + 1)] = tangent(i, j) / 4
            psi_edges[j, dim * edge : dim * (edge + 1)] = tangent(j, i) / 4

        psi_k = np.hstack((psi_nodes, psi_edges))

        # Preallocation
        Psi = np.zeros((dim * (dim + 2), dim * (dim + 1 + n_edges)))

        # Evaluate the basis functions of the face-dofs
        for dof, (i, j) in enumerate(zip(loc_nodes, opp_nodes)):
            # Face-dofs are one at their respective nodes
            Psi[dof, dim * i : dim * (i + 1)] = tangent(j, i)
            # Face-dofs are a half at the adjacent edges
            for edge in node_edges[i]:
                point = dim + 1 + edge
                Psi[dof, dim * point : dim * (point + 1)] = 0.5 * tangent(j, i)
            # See docs/reports/RT1.md
            Psi[dof] -= psi_k[j] - psi_k[i]
            Psi[dof] *= signs[dof]

        # Evaluate the basis functions of the cell-dofs
        Psi[-dim:] = psi_k[:dim]

        return Psi / (dim * volume)

    def eval_basis_functions_at_center(
        self, sd: pg.Grid, nodes_loc: np.ndarray, volume: float
    ) -> np.ndarray:
        """
        Evaluates the basis functions at the center of a cell.

        Args:
            sd (pg.Grid): The grid.
            nodes_loc (np.ndarray): Nodes of the cell.
            volume (float): Cell volume.

        Returns:
            np.ndarray: A (3 x dim) array with the values of the cell-based basis
            functions at the cell center.
        """
        # Preallocation
        basis = np.empty((pg.AMBIENT_DIM, sd.dim))

        # As outlined in docs/reports/RT1.md, the only nonzero basis function
        # at the center are the cell-based ones, given by
        # phi_k = sum_i lambda_k lambda_i tau_ki
        for ind in np.arange(sd.dim):
            basis[:, ind] = np.sum(
                sd.nodes[:, nodes_loc] - sd.nodes[:, nodes_loc[ind]][:, None],
                axis=1,
            ) / ((sd.dim + 1) ** 2)

        return basis / (sd.dim * volume)

    def assemble_diff_matrix(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Assembles the matrix corresponding to the differential operator.

        The divergence operator :math:`\nabla \cdot` maps from :class:`pg.RT1`
        (H(div)) to :class:`pg.PwLinears` (P1 piecewise linears).

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: The differential matrix.
        """
        # The divergence corresponds to the broken divergence in this case.
        proj = self.proj_to_PwPolynomials(sd)
        pwp = self.get_PwPolynomials(self.poly_order, pg.VECTOR)()
        pwp = cast(pg.VecPwPolynomials, pwp)

        return pwp.assemble_broken_div_matrix(sd) @ proj

    def interpolate(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Interpolates a function onto the finite element space.

        Args:
            sd (pg.Grid): The grid.
            func (Callable[[np.ndarray], np.ndarray]): A function that returns the
                function values at coordinates.

        Returns:
            np.ndarray: The values of the degrees of freedom.
        """
        # The face dofs are determined as in BDM1
        interp_faces = pg.BDM1().interpolate(sd, func)

        # The cell dofs are determined by solving (d x d) linear systems, all the
        # cells at once, with the components in the plane or the line of the grid
        R = sd.rotation_matrix
        func_at_centers = R @ self.eval_func_at_coords(func, sd.cell_centers)

        # Nodes of each cell in increasing order, as the local nodes of the basis
        # functions, with the coordinates in the plane of the grid along the first
        # axis: shape (dim, num_cells, dim + 1)
        cell_nodes = sd.cell_nodes().indices.reshape(sd.num_cells, -1)
        nodes = (R @ sd.nodes)[:, cell_nodes]
        centroids = nodes.mean(axis=2, keepdims=True)

        # The cell-based basis function i at the centroid x_c is
        # (x_c - x_i) / ((dim + 1) dim volume), for the first dim nodes:
        # basis[j, c, i] is its component j in the cell c
        scaling = (sd.dim + 1) * sd.dim * sd.cell_volumes
        basis = (centroids - nodes[:, :, : sd.dim]) / scaling[:, None]

        # In each cell, the coefficients c_i such that sum_i c_i phi_i = f at the
        # center: a stack of (dim x dim) systems with the components as rows and the
        # basis functions as columns
        matrices = basis.transpose(1, 0, 2)
        rhs = func_at_centers.T[:, :, None]
        coeffs = np.linalg.solve(matrices, rhs)[:, :, 0]

        # The dofs are ordered as (local, cell)
        interp_cells = coeffs.T.ravel()

        return np.hstack((interp_faces, interp_cells))

    def assemble_nat_bc(
        self, sd: pg.Grid, func: Callable[[np.ndarray], np.ndarray], b_faces: np.ndarray
    ) -> np.ndarray:
        r"""
        Assembles the natural boundary condition term
        :math:`(v \cdot n, g)_{\partial\Omega}` with :math:`v` a test function in
        :class:`pg.RT1` and :math:`g` the prescribed datum.

        Args:
            sd (pg.Grid): The grid.
            func (Callable[[np.ndarray], np.ndarray]): The function that defines
                the natural boundary condition.
            b_faces (np.ndarray): The boundary faces, as a boolean mask or as indices.

        Returns:
            np.ndarray: The assembled natural boundary condition term.
        """
        vals = np.zeros(self.ndof(sd))
        bdm1 = pg.BDM1()
        vals[: bdm1.ndof(sd)] = bdm1.assemble_nat_bc(sd, func, b_faces)

        return vals

    def assemble_lumped_matrix(
        self, sd: pg.Grid, data: dict | None = None
    ) -> sps.csc_array:
        r"""
        Assembles the lumped matrix for the given grid, representing a block-diagonal
        approximation of the mass matrix :math:`(K^{-1} q, v)`, with
        :math:`q, v \in \mathbb{RT}_1(\Omega)` and :math:`K` the diffusion tensor.
        The lumped matrix is computed using the integration rule from Egger & Radu
        (2020).

        We may choose to eliminate this function and revert to the parent
        implementation in pg.Discretization.

        Args:
            sd (pg.Grid): The grid.
            data (dict | None): Optional data dictionary.

        Returns:
            sps.csc_array: The assembled lumped matrix.
        """
        bdm1 = pg.BDM1(self.keyword)
        bdm1_lumped = bdm1.assemble_lumped_matrix(sd, data) / (sd.dim + 2)

        inv_K = pg.get_cell_data(
            sd, data, self.keyword, pg.SECOND_ORDER_TENSOR, pg.MATRIX
        )

        # Allocate the data to store matrix P entries
        size = sd.dim * sd.dim * sd.num_cells
        rows_I = np.empty(size, dtype=int)
        cols_J = np.empty(size, dtype=int)
        data_IJ = np.empty(size)
        idx = 0

        # Compute the opposite nodes for each face
        opposite_nodes = sd.compute_opposite_nodes()

        for c in range(sd.num_cells):
            # For the current cell retrieve its faces
            loc = slice(sd.cell_faces.indptr[c], sd.cell_faces.indptr[c + 1])
            nodes_loc = np.sort(opposite_nodes.data[loc])

            P = self.eval_basis_functions_at_center(sd, nodes_loc, sd.cell_volumes[c])
            weight = inv_K.values[:, :, c]

            A = P.T @ weight @ P * sd.cell_volumes[c] * (sd.dim + 1) / (sd.dim + 2)

            loc_cell_dofs = sd.num_cells * np.arange(sd.dim) + c

            # Save values for projection P local matrix in the global structure
            cols = np.tile(loc_cell_dofs, (loc_cell_dofs.size, 1))
            loc_idx = slice(idx, idx + A.size)
            rows_I[loc_idx] = cols.T.ravel()
            cols_J[loc_idx] = cols.ravel()
            data_IJ[loc_idx] = A.ravel()
            idx += A.size

        # Construct the global matrix
        shape = [sd.num_cells * sd.dim] * 2
        cell_dof_lumped = sps.csc_array((data_IJ, (rows_I, cols_J)), shape=shape)

        return sps.csc_array(sps.block_diag((bdm1_lumped, cell_dof_lumped)))

    @weak_cache
    def proj_to_PwPolynomials(self, sd: pg.Grid) -> sps.csc_array:
        r"""
        Constructs the projection matrix from the current finite element space to the
        VecPwQuadratics space. The projection operator :math:`\Pi` takes a function
        from :class:`pg.RT1` and maps it to a piecewise quadratic
        function in :class:`pg.VecPwQuadratics`.

        The matrix is cached for each grid, since it is assembled with a loop over the
        cells.

        Args:
            sd (pg.Grid): The grid.

        Returns:
            sps.csc_array: A sparse array in CSC format representing the projection from
            the current space to VecPwQuadratics.
        """
        # overestimate the size of a local computation
        loc_size = (
            sd.dim * (3 * sd.dim + 2) * ((sd.dim * (sd.dim + 1)) // 2) + sd.dim**2
        )
        size = loc_size * sd.num_cells
        rows_I = np.empty(size, dtype=int)
        cols_J = np.empty(size, dtype=int)
        data_IJ = np.empty(size)
        idx = 0

        opposite_nodes = sd.compute_opposite_nodes()

        # Coordinates of the nodes in the plane or the line of the grid
        coords = sd.rotation_matrix @ sd.nodes

        range_disc = pg.VecPwQuadratics()

        # The basis functions are evaluated point by point, with the dim components
        # of each point together, while the local dofs of VecPwQuadratics are ordered
        # component by component
        n_dof_per_cell = sd.dim * range_disc.base_discr.ndof_per_element(sd.dim)
        rearrange = np.reshape(np.arange(n_dof_per_cell), (sd.dim, -1)).ravel(order="F")

        for c in range(sd.num_cells):
            nodes_loc, faces_loc, signs_loc = self.reorder_faces(
                sd.cell_faces, opposite_nodes, c
            )

            Psi = self.eval_basis_functions(
                coords[:, nodes_loc], signs_loc, sd.cell_volumes[c]
            )

            Psi_i, Psi_j = np.nonzero(Psi)
            Psi_v = Psi[Psi_i, Psi_j]

            # Extract indices of local dofs
            loc_dofs = self.local_dofs_of_cell(sd, faces_loc, c)

            # Extract local dofs of VecPwQuadratics
            ran_dofs = range_disc.local_dofs_of_cell(sd, c)
            ran_dofs = ran_dofs[rearrange]

            # Save values of the local matrix in the global structure
            loc_idx = slice(idx, idx + Psi_v.size)
            rows_I[loc_idx] = ran_dofs[Psi_j]
            cols_J[loc_idx] = loc_dofs[Psi_i]
            data_IJ[loc_idx] = Psi_v
            idx += Psi_v.size

        # Construct the global matrices
        shape = (range_disc.ndof(sd), self.ndof(sd))
        return sps.csc_array((data_IJ[:idx], (rows_I[:idx], cols_J[:idx])), shape=shape)
