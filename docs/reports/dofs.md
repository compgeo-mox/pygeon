# Degrees of Freedom

This document describes the degrees of freedom (DOFs) for each finite element space
available in PyGeoN, and how they are laid out in the global solution vector.



## Scalar spaces

### `Lagrange1` — $H^1$, piecewise linear ([source](https://github.com/compgeo-mox/pygeon/blob/main/src/pygeon/discretizations/fem/h1.py#L135))

One DOF per mesh **node**.

$$N_\text{dof} = N_\text{nodes}$$

**DOF meaning.** Each DOF is the function value at the corresponding node.

**DOF ordering.** DOF $n$ has global index $n$ (directly indexed by node number).

### `Lagrange2` — $H^1$, piecewise quadratic ([source](https://github.com/compgeo-mox/pygeon/blob/main/src/pygeon/discretizations/fem/h1.py#L291))

One DOF per mesh **node** and one DOF per mesh **edge**.

$$N_\text{dof} = N_\text{nodes} + N_\text{edges}$$

**DOF meaning.** The two sets are heterogeneous: nodal DOFs are function values at nodes; edge DOFs are function values at edge midpoints.

**DOF ordering.** All nodal DOFs come first (index = node number), followed by all edge DOFs (global index of edge $e$ = $N_\text{nodes} + e$).

### `PwConstants` — $L^2$, piecewise constant ([source](https://github.com/compgeo-mox/pygeon/blob/main/src/pygeon/discretizations/fem/l2.py#L687))

One DOF per mesh **cell**.

$$N_\text{dof} = N_\text{cells}$$

**DOF meaning.** Each DOF is the integral over the cell of the function.

**DOF ordering.** DOF $c$ has global index $c$ (directly indexed by cell number).

### `PwLinears` — $L^2$, piecewise linear (broken) ([source](https://github.com/compgeo-mox/pygeon/blob/main/src/pygeon/discretizations/fem/l2.py#L754))

$(d+1)$ DOFs per cell (one per local node), totalling:

$$N_\text{dof} = (d+1) \, N_\text{cells}$$

**DOF meaning.** Each DOF is the coefficient of the corresponding local linear basis function, i.e. the function value at a local node of the cell.

**DOF ordering.** Cell index varies fastest: the $k$-th local basis function of cell $c$ has global index $k \cdot N_\text{cells} + c$.

### `PwQuadratics` — $L^2$, piecewise quadratic (broken) ([source](https://github.com/compgeo-mox/pygeon/blob/main/src/pygeon/discretizations/fem/l2.py#L838))

Piecewise degree-2 polynomials, discontinuous across cell boundaries. The local basis
is the Lagrange basis of degree 2, giving $\tfrac{(d+1)(d+2)}{2}$ DOFs per cell: one per
vertex plus one per edge (midpoint) of each simplex. The total count is:

$$N_\text{dof} = \frac{(d+1)(d+2)}{2}\,N_\text{cells}$$

**DOF meaning.** The local DOFs are heterogeneous within each cell: the first $(d+1)$ are function values at the cell vertices, in increasing order of their index, and the remaining $\tfrac{d(d+1)}{2}$ are function values at the midpoints of the cell edges, ordered as the pairs of local vertices $(0, 1), (0, 2), \ldots, (d-1, d)$.

**DOF ordering.** Cell index varies fastest: the $k$-th local basis function of cell $c$ has global index $k \cdot N_\text{cells} + c$.

### `PwPolynomials` of order $k$ — $L^2$, piecewise polynomial (broken) ([source](https://github.com/compgeo-mox/pygeon/blob/main/src/pygeon/discretizations/fem/l2.py#L11))

The generic class behind the three above: a class of a higher order only sets `poly_order`.
The local basis is the Lagrange basis of degree $k$, giving $\binom{d+k}{k}$ DOFs per cell:

$$N_\text{dof} = \binom{d+k}{k}\,N_\text{cells}$$

**DOF meaning.** For $k \geq 1$, each DOF is the function value at a point $\lambda = \alpha / k$ of the cell, in barycentric coordinates, with $\alpha \in \mathbb{N}^{d+1}$ and $|\alpha| = k$: first the vertices, then the points on the edges, on the faces, and in the interior, so that the orders 1 and 2 are the ones above. For $k = 0$ the DOF is the integral over the cell. The local operators are computed in the Bernstein basis of `BernsteinBasis` and changed to the Lagrange one.

**DOF ordering.** Cell index varies fastest: the $i$-th local basis function of cell $c$ has global index $i \cdot N_\text{cells} + c$.

### `RT0` — $H(\text{div})$, lowest-order Raviart–Thomas ([source](https://github.com/compgeo-mox/pygeon/blob/main/src/pygeon/discretizations/fem/hdiv.py#L110))

One DOF per mesh **face**.

$$N_\text{dof} = N_\text{faces}$$

**DOF meaning.** Each DOF is the integral of the normal component of the field across the face: $\int_f \mathbf{u} \cdot \mathbf{n}_f \, ds$. 

**DOF ordering.** DOF $f$ has global index $f$ (directly indexed by face number).


### `BDM1` — $H(\text{div})$, first-order Brezzi–Douglas–Marini ([source](https://github.com/compgeo-mox/pygeon/blob/main/src/pygeon/discretizations/fem/hdiv.py#L261))

Like RT0 the normal flux across each face is the key quantity, but here the flux is
allowed to vary *linearly* over the face. This requires one DOF per (face, node) pair.
Since each face of a $d$-simplex has exactly $d$ nodes:

$$N_\text{dof} = d \cdot N_\text{faces}$$

**DOF meaning.** Each DOF is the normal component of the field at a node of the face, scaled by the face area: $|f|\,\mathbf{u}(\mathbf{x}_i) \cdot \mathbf{n}_f$, where $\mathbf{x}_i$ is the node $i$ of face $f$, in the order of `sd.face_nodes`, and $\mathbf{n}_f$ is the unit normal of the face.

**DOF ordering.** The DOFs are grouped by node-position within the face: the first
$N_\text{faces}$ entries correspond to the first node of each face, the next
$N_\text{faces}$ entries to the second node, and so on. The global index of DOF $(f,i)$
is $f + i\,N_\text{faces}$, $i = 0,\ldots,d-1$.


### `RT1` — $H(\text{div})$, first-order Raviart–Thomas ([source](https://github.com/compgeo-mox/pygeon/blob/main/src/pygeon/discretizations/fem/hdiv.py#L461))

$d$ DOFs per face and $d$ DOFs per cell.

$$N_\text{dof} = d\,(N_\text{faces} + N_\text{cells})$$

**DOF meaning.** The two sets are heterogeneous: face DOFs are those of `BDM1`, the normal components of the field at the nodes of each face scaled by its area; cell DOFs are the coefficients of the $d$ cell basis functions such that the interpolant equals the field at the cell center, where the face basis functions vanish.

**DOF ordering.** The global vector is split into a face block followed by a cell
block, each further divided into $d$ sub-blocks of uniform size.

Global index of face DOF $(f, k)$: $f + k\,N_\text{faces}$; global index of cell DOF
$(c, k)$: $d\,N_\text{faces} + c + k\,N_\text{cells}$.


### `NedelecR0` — $H(\text{curl})$, lowest-order Nédélec ([source](https://github.com/compgeo-mox/pygeon/blob/main/src/pygeon/discretizations/fem/hcurl.py#L11))

One DOF per mesh **edge**.

$$N_\text{dof} = N_\text{edges}$$

**DOF meaning.** Each DOF is the integral of the tangential component of the field along the edge: $\int_e \mathbf{u} \cdot \boldsymbol{\tau}_e \, ds$, with $\boldsymbol{\tau}_e$ the tangent along the orientation of the edge, from the node with entry $-1$ to the one with entry $1$ in `sd.edge_nodes`.

**DOF ordering.** DOF $e$ has global index $e$ (directly indexed by edge number).


### `NedelecF1` — $H(\text{curl})$, first-order Nédélec ([source](https://github.com/compgeo-mox/pygeon/blob/main/src/pygeon/discretizations/fem/hcurl.py#L192))

Analogous to BDM1 but for tangential circulations: the tangential component along each
edge is allowed to vary linearly, requiring one DOF per (edge, node) pair. Each edge
has exactly 2 endpoint nodes in any dimension, giving:

$$N_\text{dof} = 2\,N_\text{edges}$$

**DOF meaning.** Each DOF is the tangential component of the field at a node of the edge, scaled by the edge length: $|e|\,\mathbf{u}(\mathbf{x}_i) \cdot \boldsymbol{\tau}_e$, where $\boldsymbol{\tau}_e$ is the unit tangent along the orientation of the edge, the same for its two nodes and as for `NedelecR0`. The nodes of an edge are in the order of the indices of `sd.edge_nodes`.

**DOF ordering.** Two blocks of $N_\text{edges}$ each (one per endpoint): the global
index of DOF $(e, i)$ is $e + i\,N_\text{edges}$, $i \in \{0, 1\}$.


## Vector-valued spaces

A vector-valued space `Vec<X>` wraps the corresponding scalar space `<X>` and
replicates its DOFs for each spatial component. The total DOF count is:

$$N_\text{dof} = d \cdot N_\text{dof}^{\text{scalar}}$$

### DOF layout

All vector spaces use a **component-block** ordering: first all DOFs of the
$x$-component, then all DOFs of the $y$-component, and so on.  

### Coordinates on grids of lower dimension

A grid of dimension $d < 3$ may lie anywhere in space, e.g. a tilted plane. Two sets of
coordinates are then involved:

- **Ambient coordinates** $(x, y, z)$, for everything the user passes in or gets out:
  the functions given to `interpolate` and `assemble_nat_bc`, the data (vector fields,
  tensors), and the values returned by `eval_at_cell_centers`. Vectors always have 3
  components and tensors are $3 \times 3$.
- **Coordinates of the grid**, for the DOFs only: the $d$ components of a vector-valued
  space are taken along the rows of `sd.rotation_matrix` $R$, of shape $d \times 3$,
  an orthonormal basis of the plane or the line of the grid.

The conversion is done inside the discretization. For a function $f$ in the ambient
coordinates, the DOFs of the component $i$ are the ones of $(R f)_i$, the component of
$f$ along the row $i$ of $R$, in the underlying scalar space. Back, the value at a
cell center in the ambient coordinates is $R^\top$ times the $d$ components, so that
only the part of $f$ in the plane is represented: $P f$, with $P = R^\top R$ the
projection on the plane. For a matrix-valued space the rows are converted in the same
way, and the columns by the underlying vector-valued space, so that a matrix $F$ is
represented by $P F P$.

On a grid of dimension 3, of dimension 2 in the plane $z = 0$, or of dimension 1 on the
$x$ axis, $R$ keeps the first $d$ ambient coordinates, and the two sets coincide on them.

## Matrix-valued spaces

The matrix-valued $L^2$ spaces `MatPwConstants`, `MatPwLinears`, and
`MatPwQuadratics` replicate the DOFs of their underlying scalar piecewise
polynomial spaces for each entry of the $d \times d$ tensor.

$$N_\text{dof} = d^2 \cdot N_\text{dof}^{\text{scalar}}$$

### DOF layout

The tensor is **unrolled row-wise** and stored in $d^2$ consecutive blocks of
size $N_\text{dof}^{\text{scalar}}$. 

Equivalently, the global DOF index for component $(i,j)$ of scalar DOF $k$ is:

$$\text{global index} = (i \cdot d + j) \cdot N_\text{dof}^{\text{scalar}} + k$$

Note that `VecBDM1` / `VecRT0` classes serve as matrix-valued $H(\text{div})$ spaces
for tensors but their degrees of freedom are vector-valued; 
their DOF layout follows the same row-major block structure.

## Symmetric a matrix-valued space

In the symmetric matrix-valued spaces (`SymMatPwConstants`, `SymMatPwLinears`, 
`SymMatPwQuadratics`) only the upper triangular part of the DOF is stored following the 
row-major block structure as in the matrix-valued spaces. 