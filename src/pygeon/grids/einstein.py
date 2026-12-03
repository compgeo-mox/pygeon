"""
Grids of hats, the aperiodic monotiles of Smith, Myers, Kaplan, and Goodman-Strauss,
"An aperiodic monotile", Combinatorial Theory 4(1), 2024, doi:10.5070/C64163843.

The hats are built by substitution of the metatiles H, T, P, and F, as in the hatviz
app by Craig S. Kaplan, https://github.com/isohedral/hatviz, from which the outlines of
the hat and of the first metatiles, the rules that join the metatiles into a patch, and
the construction of the metatiles of the next level from the patch are taken.
"""

# The license of hatviz:
#
# BSD 3-Clause License
#
# Copyright (c) 2023, Craig S. Kaplan
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import numpy as np
import porepy as pp

import pygeon as pg

# Height of the equilateral triangles of side one of the hexagonal lattice
HALF_SQRT3 = np.sqrt(3) / 2


def _lattice_point(x: float, y: float) -> np.ndarray:
    """The point x a + y b, with a = (1, 0) and b = (1/2, sqrt(3)/2)."""
    return np.array([x + 0.5 * y, HALF_SQRT3 * y])


# The vertices of the hat, counterclockwise
HAT_OUTLINE = np.array(
    [
        _lattice_point(x, y)
        for x, y in [
            (0, 0),
            (-1, -1),
            (0, -2),
            (2, -2),
            (2, -1),
            (4, -2),
            (5, -1),
            (4, 0),
            (3, 0),
            (2, 2),
            (0, 3),
            (0, 2),
            (-1, 2),
        ]
    ]
).T


def _affine(a: float, b: float, c: float, d: float, e: float, f: float) -> np.ndarray:
    """The affine map x -> [[a, b], [d, e]] x + [c, f], as a 3 x 3 matrix."""
    return np.array([[a, b, c], [d, e, f], [0.0, 0.0, 1.0]])


def _translation(shift: np.ndarray) -> np.ndarray:
    """The translation by shift, as a 3 x 3 matrix."""
    return _affine(1.0, 0.0, shift[0], 0.0, 1.0, shift[1])


def _rotation(angle: float, center: np.ndarray) -> np.ndarray:
    """The counterclockwise rotation by angle about center, as a 3 x 3 matrix."""
    cos, sin = np.cos(angle), np.sin(angle)
    rotation = _affine(cos, -sin, 0.0, sin, cos, 0.0)
    return _translation(center) @ rotation @ _translation(-center)


def _apply(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
    """The image of the point under the affine map."""
    return transform[:2, :2] @ point + transform[:2, 2]


def _segment_map(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The rotation, scaling, and translation that map (0, 0) to p and (1, 0) to q."""
    d = q - p
    return _affine(d[0], -d[1], p[0], d[1], d[0], p[1])


def _match_segments(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> np.ndarray:
    """The rotation, scaling, and translation that map p1 to p2 and q1 to q2."""
    return _segment_map(p2, q2) @ np.linalg.inv(_segment_map(p1, q1))


def _intersect_lines(
    p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray
) -> np.ndarray:
    """The intersection of the line through p1 and q1 with the one through p2, q2."""
    matrix = np.column_stack((q1 - p1, p2 - q2))
    coeffs = np.linalg.solve(matrix, p2 - p1)
    return p1 + coeffs[0] * (q1 - p1)


class _MetaTile:
    """
    A polygon made of hats or of smaller metatiles, each placed by an affine map.
    """

    def __init__(self, outline: list[np.ndarray]) -> None:
        """
        Args:
            outline (list[np.ndarray]): The vertices of the polygon.
        """
        self.outline = outline
        self.children: list[tuple[np.ndarray, "_MetaTile | None"]] = []

    def add_child(self, transform: np.ndarray, tile: "_MetaTile | None") -> None:
        """
        Args:
            transform (np.ndarray): The affine map that places the child.
            tile (_MetaTile | None): The child, or None for a hat.
        """
        self.children.append((transform, tile))

    def child_vertex(self, child: int, vertex: int) -> np.ndarray:
        """The vertex of the outline of the child, placed in the metatile."""
        transform, tile = self.children[child]
        assert tile is not None
        return _apply(transform, tile.outline[vertex])

    def recentre(self) -> None:
        """Translate the metatile so that the mean of its vertices is the origin."""
        center = np.mean(self.outline, axis=0)
        self.outline = [vertex - center for vertex in self.outline]
        shift = _translation(-center)
        self.children = [(shift @ T, tile) for T, tile in self.children]

    def hat_transforms(self, transform: np.ndarray) -> list[np.ndarray]:
        """
        Args:
            transform (np.ndarray): The affine map that places the metatile.

        Returns:
            list[np.ndarray]: The affine maps that place the hats of the metatile.
        """
        transforms = []
        for child_transform, tile in self.children:
            if tile is None:
                transforms.append(transform @ child_transform)
            else:
                transforms.extend(tile.hat_transforms(transform @ child_transform))
        return transforms


def _first_metatiles() -> list[_MetaTile]:
    """The metatiles H, T, P, and F of the first level, made of 4, 1, 2, and 2 hats."""
    # H has three hats and a reflected one in the middle
    H = _MetaTile(
        [
            np.array([0.0, 0.0]),
            np.array([4.0, 0.0]),
            np.array([4.5, HALF_SQRT3]),
            np.array([2.5, 5 * HALF_SQRT3]),
            np.array([1.5, 5 * HALF_SQRT3]),
            np.array([-0.5, HALF_SQRT3]),
        ]
    )
    hat = list(HAT_OUTLINE.T)
    H.add_child(_match_segments(hat[5], hat[7], H.outline[5], H.outline[0]), None)
    H.add_child(_match_segments(hat[9], hat[11], H.outline[1], H.outline[2]), None)
    H.add_child(_match_segments(hat[5], hat[7], H.outline[3], H.outline[4]), None)
    reflected = _affine(-0.5, -HALF_SQRT3, 0.0, HALF_SQRT3, -0.5, 0.0) @ _affine(
        0.5, 0.0, 0.0, 0.0, -0.5, 0.0
    )
    H.add_child(_translation(np.array([2.5, HALF_SQRT3])) @ reflected, None)

    T = _MetaTile(
        [np.array([0.0, 0.0]), np.array([3.0, 0.0]), np.array([1.5, 3 * HALF_SQRT3])]
    )
    T.add_child(_affine(0.5, 0.0, 0.5, 0.0, 0.5, HALF_SQRT3), None)

    # P and F have the same two hats
    two_hats = [
        _affine(0.5, 0.0, 1.5, 0.0, 0.5, HALF_SQRT3),
        _translation(np.array([0.0, 2 * HALF_SQRT3]))
        @ _affine(0.5, HALF_SQRT3, 0.0, -HALF_SQRT3, 0.5, 0.0)
        @ _affine(0.5, 0.0, 0.0, 0.0, 0.5, 0.0),
    ]
    P = _MetaTile(
        [
            np.array([0.0, 0.0]),
            np.array([4.0, 0.0]),
            np.array([3.0, 2 * HALF_SQRT3]),
            np.array([-1.0, 2 * HALF_SQRT3]),
        ]
    )
    F = _MetaTile(
        [
            np.array([0.0, 0.0]),
            np.array([3.0, 0.0]),
            np.array([3.5, HALF_SQRT3]),
            np.array([3.0, 2 * HALF_SQRT3]),
            np.array([-1.0, 2 * HALF_SQRT3]),
        ]
    )
    for transform in two_hats:
        P.add_child(transform, None)
        F.add_child(transform, None)

    return [H, T, P, F]


# The rules that join the metatiles into a patch, one child at a time. A rule
# [child, edge, label, new_edge] places the metatile label so that its edge new_edge
# lies on the edge of the child, in the opposite direction. A rule
# [child, vertex, other_child, other_vertex, label, new_edge] places it so that its
# edge new_edge runs from the vertex of the other child to the vertex of the child.
PATCH_RULES: list[list] = [
    [0, 0, "P", 2],
    [1, 0, "H", 2],
    [2, 0, "P", 2],
    [3, 0, "H", 2],
    [4, 4, "P", 2],
    [0, 4, "F", 3],
    [2, 4, "F", 3],
    [4, 1, 3, 2, "F", 0],
    [8, 3, "H", 0],
    [9, 2, "P", 0],
    [10, 2, "H", 0],
    [11, 4, "P", 2],
    [12, 0, "H", 2],
    [13, 0, "F", 3],
    [14, 2, "F", 1],
    [15, 3, "H", 4],
    [8, 2, "F", 1],
    [17, 3, "H", 0],
    [18, 2, "P", 0],
    [19, 2, "H", 2],
    [20, 4, "F", 3],
    [20, 0, "P", 2],
    [22, 0, "H", 2],
    [23, 4, "F", 3],
    [23, 0, "F", 3],
    [16, 0, "P", 2],
    [9, 4, 0, 2, "T", 2],
    [4, 0, "F", 3],
]


def _patch(metatiles: list[_MetaTile]) -> _MetaTile:
    """
    Args:
        metatiles (list[_MetaTile]): The metatiles H, T, P, and F of a level.

    Returns:
        _MetaTile: The patch of 29 metatiles, an H followed by the ones placed by
        PATCH_RULES, from which the metatiles of the next level are cut.
    """
    by_label = dict(zip("HTPF", metatiles))
    patch = _MetaTile([])
    patch.add_child(np.eye(3), by_label["H"])
    placed = [by_label["H"]]

    for rule in PATCH_RULES:
        match rule:
            case [child, edge, label, new_edge]:
                num_vertices = len(placed[child].outline)
                start = patch.child_vertex(child, (edge + 1) % num_vertices)
                end = patch.child_vertex(child, edge)
            case [child, vertex, other_child, other_vertex, label, new_edge]:
                start = patch.child_vertex(other_child, other_vertex)
                end = patch.child_vertex(child, vertex)

        tile = by_label[label]
        num_new_vertices = len(tile.outline)
        new_start = tile.outline[new_edge]
        new_end = tile.outline[(new_edge + 1) % num_new_vertices]
        patch.add_child(_match_segments(new_start, new_end, start, end), tile)
        placed.append(tile)

    return patch


def _next_metatiles(patch: _MetaTile) -> list[_MetaTile]:
    """
    Args:
        patch (_MetaTile): The patch of the metatiles of a level.

    Returns:
        list[_MetaTile]: The metatiles H, T, P, and F of the next level, each a group of
        children of the patch with a new outline through some of their vertices.
    """
    vertex = patch.child_vertex
    bps1 = vertex(8, 2)
    bps2 = vertex(21, 2)
    rbps = _apply(_rotation(-2 * np.pi / 3, bps1), bps2)
    p72 = vertex(7, 2)
    p252 = vertex(25, 2)
    llc = _intersect_lines(bps1, rbps, vertex(6, 2), p72)

    # The outline of H turns by pi / 3 at each vertex
    step = vertex(6, 2) - llc
    turn = _rotation(-np.pi / 3, np.zeros(2))
    H_outline = [llc, bps1]
    step = _apply(turn, step)
    H_outline.append(H_outline[1] + step)
    H_outline.append(vertex(14, 2))
    step = _apply(turn, step)
    H_outline.append(H_outline[3] - step)
    H_outline.append(vertex(6, 2))

    P_outline = [p72, p72 + bps1 - llc, bps1, llc]
    F_outline = [bps2, vertex(24, 2), vertex(25, 0), p252, p252 + llc - bps1]

    T_first = H_outline[1] + H_outline[4] - H_outline[5]
    T_second = _apply(_rotation(-np.pi / 3, T_first), H_outline[2])
    T_outline = [T_first, T_second, H_outline[2]]

    # The children of the patch in each metatile
    groups = [
        (H_outline, [0, 9, 16, 27, 26, 6, 1, 8, 10, 15]),
        (T_outline, [11]),
        (P_outline, [7, 2, 3, 4, 28]),
        (F_outline, [21, 20, 22, 23, 24, 25]),
    ]
    metatiles = []
    for outline, children in groups:
        metatile = _MetaTile(outline)
        for child in children:
            metatile.add_child(*patch.children[child])
        metatile.recentre()
        metatiles.append(metatile)

    return metatiles


class EinSteinGrid(pg.Grid):
    """
    A grid of hats, the aperiodic monotiles, in the unit square: the hats of one of the
    metatiles H, T, P, or F after a number of substitutions. Each hat has a hanging node
    on its long edge, where a vertex of a neighboring hat lies.
    """

    def __init__(self, level: int, metatile: str = "H") -> None:
        """
        Initialize the EinSteinGrid object.

        Args:
            level (int): The level of the metatile: at level 1, H, T, P, and F have 4,
                1, 2, and 2 hats, and each further level substitutes the metatiles.
            metatile (str): The metatile, "H", "T", "P", or "F". Defaults to "H".

        Raises:
            ValueError: If the level is smaller than 1 or the metatile is unknown.
        """
        if level < 1:
            raise ValueError(f"The level must be at least 1, while it is {level}.")
        if metatile not in ("H", "T", "P", "F"):
            raise ValueError(f"The metatile must be H, T, P, or F, not {metatile}.")

        metatiles = _first_metatiles()
        for _ in range(level - 1):
            metatiles = _next_metatiles(_patch(metatiles))
        root = metatiles["HTPF".index(metatile)]
        transforms = np.array(root.hat_transforms(np.eye(3)))
        num_hats = transforms.shape[0]

        # The vertices of the hat with the hanging node, at the midpoint of the third
        # edge, which is twice as long as the others
        midpoint = 0.5 * (HAT_OUTLINE[:, 2] + HAT_OUTLINE[:, 3])
        outline = np.insert(HAT_OUTLINE, 3, midpoint, axis=1)

        # The vertices of each hat, of shape (2, num_hats, num_vertices)
        linear = transforms[:, :2, :2]
        shift = transforms[:, :2, 2]
        vertices = np.einsum("hij,jk->ihk", linear, outline) + shift.T[:, :, None]

        # The vertices of all the hats, one hat after the other, rescaled to the unit
        # square with the same aspect ratio
        points = np.zeros((3, vertices[0].size))
        points[:2] = vertices.reshape((2, -1))
        points -= points.min(axis=1, keepdims=True)
        points /= points.max()

        coords, _, cell_nodes = pp.array_operations.uniquify_point_set(points, 1e-8)
        cell_nodes = cell_nodes.reshape((num_hats, -1))

        # The reflected hats are clockwise, so their nodes are reversed
        reflected = np.linalg.det(linear) < 0
        cell_nodes[reflected] = cell_nodes[reflected, ::-1]

        face_nodes, cell_faces = pg.polygon_connectivity([cell_nodes.T])

        super().__init__(2, coords, face_nodes, cell_faces, "EinSteinGrid")
