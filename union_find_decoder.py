from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple
import numpy as np

@dataclass(frozen=True)
class _Edge:
    u: int
    v: int
    qubit: int

class _UnionFind:

    def __init__(self, parity: Sequence[int], is_boundary: Sequence[bool]):
        n = len(parity)
        self.parent = list(range(n))
        self.rank = [0] * n
        self.parity = [int(x) for x in parity]
        self.touches_boundary = [bool(x) for x in is_boundary]

    def find(self, item: int) -> int:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: int, right: int) -> int:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return left_root
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = (right_root, left_root)
        self.parent[right_root] = left_root
        self.parity[left_root] ^= self.parity[right_root]
        self.touches_boundary[left_root] = self.touches_boundary[left_root] or self.touches_boundary[right_root]
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1
        return left_root

class UnionFind:

    def __init__(self, n_elements: int):
        if isinstance(n_elements, (bool, np.bool_)) or not isinstance(n_elements, (int, np.integer)):
            raise TypeError('n_elements must be an integer')
        if n_elements < 0:
            raise ValueError('n_elements must be non-negative')
        self.parent = list(range(int(n_elements)))
        self.rank = [0] * int(n_elements)
        self.sizes = [1] * int(n_elements)

    def find(self, item: int) -> int:
        if not isinstance(item, (int, np.integer)) or not 0 <= item < len(self.parent):
            raise IndexError('item is outside the disjoint-set forest')
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: int, right: int) -> bool:
        root_left, root_right = (self.find(left), self.find(right))
        if root_left == root_right:
            return False
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = (root_right, root_left)
        self.parent[root_right] = root_left
        self.sizes[root_left] += self.sizes[root_right]
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1
        return True

    def size(self, item: int) -> int:
        return self.sizes[self.find(item)]

class UnionFindDecoder:

    def __init__(self, distance: int):
        if isinstance(distance, (bool, np.bool_)) or not isinstance(distance, (int, np.integer)):
            raise TypeError('distance must be an integer')
        if distance < 3 or distance % 2 == 0:
            raise ValueError('distance must be an odd integer >= 3')
        self.distance = int(distance)
        self.n_physical_qubits = self.distance ** 2
        self.n_x_stabilizers = (self.n_physical_qubits - 1) // 2
        self.n_z_stabilizers = (self.n_physical_qubits - 1) // 2
        self.n_stabilizers = self.n_x_stabilizers + self.n_z_stabilizers
        self.H_X, self.H_Z = self._build_stabilizer_matrices()
        self.h_x = self.H_X
        self.h_z = self.H_Z
        self._validate_code_geometry()
        self.logical_x = np.zeros(self.n_physical_qubits, dtype=np.uint8)
        self.logical_x[:self.distance] = 1
        self.logical_z = np.zeros(self.n_physical_qubits, dtype=np.uint8)
        self.logical_z[::self.distance] = 1
        self._x_graph = self._build_decoding_graph(self.H_Z)
        self._z_graph = self._build_decoding_graph(self.H_X)

    def _build_stabilizer_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        d = self.distance
        x_checks: List[List[int]] = []
        z_checks: List[List[int]] = []
        for row in range(d - 1):
            for col in range(d - 1):
                support = [row * d + col, row * d + col + 1, (row + 1) * d + col, (row + 1) * d + col + 1]
                (x_checks if (row + col) % 2 == 0 else z_checks).append(support)
        boundary = {'top': (False, 0), 'bottom': (False, 1), 'left': (True, 1), 'right': (True, 0)}
        for side, (is_x, offset) in boundary.items():
            for k in range(offset, d - 1, 2):
                if side == 'top':
                    support = [k, k + 1]
                elif side == 'bottom':
                    support = [(d - 1) * d + k, (d - 1) * d + k + 1]
                elif side == 'left':
                    support = [k * d, (k + 1) * d]
                else:
                    support = [k * d + d - 1, (k + 1) * d + d - 1]
                (x_checks if is_x else z_checks).append(support)

        def to_matrix(checks: Sequence[Sequence[int]]) -> np.ndarray:
            matrix = np.zeros((len(checks), self.n_physical_qubits), dtype=np.uint8)
            for row, support in enumerate(checks):
                matrix[row, list(support)] = 1
            return matrix
        return (to_matrix(x_checks), to_matrix(z_checks))

    @staticmethod
    def _gf2_rank(matrix: np.ndarray) -> int:
        work = np.asarray(matrix, dtype=np.uint8).copy() & 1
        rows, cols = work.shape
        rank = 0
        for col in range(cols):
            pivot = next((row for row in range(rank, rows) if work[row, col]), None)
            if pivot is None:
                continue
            if pivot != rank:
                work[[rank, pivot]] = work[[pivot, rank]]
            for row in range(rows):
                if row != rank and work[row, col]:
                    work[row] ^= work[rank]
            rank += 1
            if rank == rows:
                break
        return rank

    def _validate_code_geometry(self) -> None:
        expected = (self.distance ** 2 - 1) // 2
        if self.H_X.shape != (expected, self.n_physical_qubits):
            raise RuntimeError('incorrect number of X stabilizers')
        if self.H_Z.shape != (expected, self.n_physical_qubits):
            raise RuntimeError('incorrect number of Z stabilizers')
        if np.any(self.H_X @ self.H_Z.T & 1):
            raise RuntimeError('constructed X and Z stabilizers do not commute')
        if self._gf2_rank(self.H_X) != expected:
            raise RuntimeError('X stabilizers are not independent')
        if self._gf2_rank(self.H_Z) != expected:
            raise RuntimeError('Z stabilizers are not independent')
        if not np.all(np.isin(self.H_X.sum(axis=0), (1, 2))):
            raise RuntimeError('invalid X-check incidence in rotated code')
        if not np.all(np.isin(self.H_Z.sum(axis=0), (1, 2))):
            raise RuntimeError('invalid Z-check incidence in rotated code')

    def _build_decoding_graph(self, parity_check: np.ndarray) -> Tuple[List[_Edge], int]:
        n_checks, n_qubits = parity_check.shape
        edges: List[_Edge] = []
        n_boundary = 0
        for qubit in range(n_qubits):
            incident = np.flatnonzero(parity_check[:, qubit]).tolist()
            if len(incident) == 2:
                edges.append(_Edge(incident[0], incident[1], qubit))
            elif len(incident) == 1:
                boundary_vertex = n_checks + n_boundary
                n_boundary += 1
                edges.append(_Edge(incident[0], boundary_vertex, qubit))
            else:
                raise RuntimeError(f'data qubit {qubit} has {len(incident)} incident checks; expected one or two')
        return (edges, n_checks + n_boundary)

    @staticmethod
    def _peel(n_checks: int, n_vertices: int, edges: Sequence[_Edge], grown: Sequence[bool], syndrome: np.ndarray, n_qubits: int) -> np.ndarray:
        adjacency: List[List[Tuple[int, int]]] = [[] for _ in range(n_vertices)]
        for edge_index, edge in enumerate(edges):
            if grown[edge_index]:
                adjacency[edge.u].append((edge.v, edge.qubit))
                adjacency[edge.v].append((edge.u, edge.qubit))
        residual = [int(bit) for bit in syndrome] + [0] * (n_vertices - n_checks)
        recovery = np.zeros(n_qubits, dtype=np.uint8)
        visited = [False] * n_vertices
        for start in range(n_vertices):
            if visited[start]:
                continue
            component: List[int] = []
            stack = [start]
            visited[start] = True
            while stack:
                vertex = stack.pop()
                component.append(vertex)
                for neighbor, _ in adjacency[vertex]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        stack.append(neighbor)
            boundary_vertices = [v for v in component if v >= n_checks]
            root = boundary_vertices[0] if boundary_vertices else component[0]
            parent = {root: -1}
            parent_qubit: dict[int, int] = {}
            order = [root]
            for vertex in order:
                for neighbor, qubit in adjacency[vertex]:
                    if neighbor not in parent:
                        parent[neighbor] = vertex
                        parent_qubit[neighbor] = qubit
                        order.append(neighbor)
            for vertex in reversed(order[1:]):
                if vertex < n_checks and residual[vertex]:
                    recovery[parent_qubit[vertex]] ^= 1
                    ancestor = parent[vertex]
                    if ancestor < n_checks:
                        residual[ancestor] ^= 1
            if not boundary_vertices and residual[root]:
                raise RuntimeError('peeling failed: an even, boundary-free cluster has odd residual parity')
        return recovery

    def _decode_css(self, syndrome: np.ndarray, parity_check: np.ndarray, graph: Tuple[List[_Edge], int]) -> np.ndarray:
        n_checks = parity_check.shape[0]
        edges, n_vertices = graph
        n_boundary = n_vertices - n_checks
        initial_parity = [int(bit) for bit in syndrome] + [0] * n_boundary
        is_boundary = [False] * n_checks + [True] * n_boundary
        uf = _UnionFind(initial_parity, is_boundary)
        growth = [1 if edge.u >= n_checks or edge.v >= n_checks else 0 for edge in edges]
        grown = [False] * len(edges)
        max_rounds = 2 * len(edges) + 1
        for _ in range(max_rounds):
            roots = {uf.find(vertex) for vertex in range(n_vertices)}
            active = {root for root in roots if uf.parity[root] and (not uf.touches_boundary[root])}
            if not active:
                break
            completed: List[Tuple[int, int]] = []
            made_progress = False
            for edge_index, edge in enumerate(edges):
                if grown[edge_index]:
                    continue
                root_u = uf.find(edge.u)
                root_v = uf.find(edge.v)
                if root_u == root_v:
                    continue
                increments = int(root_u in active) + int(root_v in active)
                if increments:
                    new_growth = min(2, growth[edge_index] + increments)
                    if new_growth != growth[edge_index]:
                        made_progress = True
                    growth[edge_index] = new_growth
                    if new_growth == 2:
                        grown[edge_index] = True
                        completed.append((edge.u, edge.v))
            for left, right in completed:
                uf.union(left, right)
            if not made_progress:
                raise RuntimeError('Union-Find growth stalled with unresolved odd clusters')
        else:
            raise RuntimeError('Union-Find growth exceeded its iteration bound')
        roots = {uf.find(vertex) for vertex in range(n_vertices)}
        unresolved = [root for root in roots if uf.parity[root] and (not uf.touches_boundary[root])]
        if unresolved:
            raise RuntimeError('decoding graph contains an unresolved odd cluster')
        recovery = self._peel(n_checks, n_vertices, edges, grown, syndrome, self.n_physical_qubits)
        measured = parity_check @ recovery & 1
        if not np.array_equal(measured, syndrome):
            raise RuntimeError('internal decoder error: peeled recovery has the wrong syndrome')
        return recovery

    @staticmethod
    def _validate_syndrome(syndrome: Iterable[int], expected_length: int, name: str) -> np.ndarray:
        array = np.asarray(syndrome)
        if array.ndim != 1 or array.shape[0] != expected_length:
            raise ValueError(f'{name} must be a one-dimensional array of length {expected_length}; got shape {array.shape}')
        if not np.all(np.isin(array, (0, 1, False, True))):
            raise ValueError(f'{name} must contain only binary values 0 and 1')
        return array.astype(np.uint8, copy=True)

    def decode_z(self, syndrome_x: Iterable[int]) -> np.ndarray:
        syndrome = self._validate_syndrome(syndrome_x, self.n_x_stabilizers, 'syndrome_x')
        return self._decode_css(syndrome, self.H_X, self._z_graph)

    def decode_x(self, syndrome_z: Iterable[int]) -> np.ndarray:
        syndrome = self._validate_syndrome(syndrome_z, self.n_z_stabilizers, 'syndrome_z')
        return self._decode_css(syndrome, self.H_Z, self._x_graph)

    def decode_pauli(self, syndrome_x: Iterable[int], syndrome_z: Iterable[int]) -> Tuple[np.ndarray, np.ndarray]:
        recovery_z = self.decode_z(syndrome_x)
        recovery_x = self.decode_x(syndrome_z)
        return (recovery_x, recovery_z)

    def qubit_index(self, row: int, col: int) -> int:
        if not (0 <= row < self.distance and 0 <= col < self.distance):
            raise IndexError('data-qubit coordinates are outside the code')
        return row * self.distance + col
