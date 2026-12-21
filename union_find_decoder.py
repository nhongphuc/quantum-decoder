"""
Union-Find Decoder for Surface Codes

Implements the Delfosse-Nickerson algorithm for decoding surface code syndromes.
Complexity: O(n * α(n)) where n is the number of qubits and α is inverse Ackermann function.

References:
    - Delfosse & Nickerson, "Almost-linear time decoding algorithm for the surface code" (2017)
      https://arxiv.org/abs/1709.06218
    
Author: Phuc Nguyen, Ph.D.
"""

from typing import List, Tuple, Dict, Set
import numpy as np
from collections import defaultdict


class UnionFind:
    """Disjoint-set data structure with path compression and union by rank."""
    
    def __init__(self, n_elements: int):
        self.parent = list(range(n_elements))
        self.rank = [0] * n_elements
        self.sizes = [1] * n_elements
        
    def find(self, x: int) -> int:
        """Find root with path compression."""
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    
    def union(self, x: int, y: int) -> bool:
        """Merge sets containing x and y. Returns True if merged, False if already same set."""
        root_x, root_y = self.find(x), self.find(y)
        
        if root_x == root_y:
            return False
            
        # Union by rank
        if self.rank[root_x] < self.rank[root_y]:
            root_x, root_y = root_y, root_x
        
        self.parent[root_y] = root_x
        self.sizes[root_x] += self.sizes[root_y]
        
        if self.rank[root_x] == self.rank[root_y]:
            self.rank[root_x] += 1
            
        return True
    
    def size(self, x: int) -> int:
        """Return size of set containing x."""
        return self.sizes[self.find(x)]


class UnionFindDecoder:
    """
    Union-Find decoder for surface codes.
    
    Algorithm:
    1. Initialize singleton clusters at each syndrome defect
    2. Iteratively grow clusters by merging neighboring ones
    3. When a cluster contains even parity (can be resolved independently), apply correction
    4. Repeat until all defects are matched and corrected
    """
    
    def __init__(self, distance: int):
            """
            Initialize a rotated planar surface-code decoder.

            Args:
                distance: Odd code distance (d >= 3).
            """
            if not isinstance(distance, (int, np.integer)):
                raise TypeError("distance must be an integer")

            if distance < 3 or distance % 2 == 0:
                raise ValueError(
                    "distance must be an odd integer >= 3"
                )

            self.distance = int(distance)

            # Rotated planar surface code
            self.n_physical_qubits = self.distance ** 2
            self.n_stabilizers = self.distance ** 2 - 1

            # Separate X and Z stabilizer counts
            self.n_x_stabilizers = (
                self.n_stabilizers // 2
            )
            self.n_z_stabilizers = (
                self.n_stabilizers // 2
            )

        
    def decode(self, syndrome: np.ndarray) -> np.ndarray:
        """
        Decode syndrome to error correction.
        
        Args:
            syndrome: Binary array of shape (n_stabilizers,) indicating which stabilizers flipped
            
        Returns:
            Recovery operation as binary array of shape (n_physical_qubits,)
        """
        assert len(syndrome) == self.n_stabilizers, f"Expected {self.n_stabilizers}, got {len(syndrome)}"
        
        # Find active syndrome defects (flipped stabilizers)
        defects = np.where(syndrome)[0].tolist()
        
        if len(defects) == 0:
            return np.zeros(self.n_physical_qubits, dtype=int)
        
        # Map defects to spatial locations (simplified: linear indexing)
        defect_coords = self._defect_to_coordinates(defects)
        
        # Union-Find initialization
        uf = UnionFind(len(defect_coords))
        
        # Create adjacency mapping (in practice, computed from lattice geometry)
        adj_map = self._build_adjacency(defect_coords)
        
        # Growth stages
        max_radius = self.distance // 2
        corrected_defects = set()
        corrections = np.zeros(self.n_physical_qubits, dtype=int)
        
        for radius in range(max_radius + 1):
            # Grow clusters up to current radius
            clusters_grown = self._grow_clusters(uf, defect_coords, adj_map, radius, corrected_defects)
            
            # Check for resolvable clusters and apply corrections
            corrections_resolved = self._resolve_clusters(uf, uf, defect_coords, corrections, corrected_defects)
            corrections |= corrections_resolved
            
            # If all defects resolved, exit early
            if len(corrected_defects) == len(defect_coords):
                break
                
        return corrections % 2  # Return mod 2 (binary recovery)
    
    def _defect_to_coordinates(self, defects: List[int]) -> List[Tuple[int, int]]:
        """Map syndrome indices to 2D lattice coordinates (implementation-specific)."""
        coords = []
        for idx in defects:
            row = idx // (self.distance * 2)
            col = idx % (self.distance * 2)
            coords.append((row, col))
        return coords
    
    def _build_adjacency(self, defect_coords: List[Tuple[int, int]]) -> Dict[int, List[int]]:
        """Build adjacency map between nearby defects on the lattice."""
        adj = defaultdict(list)
        
        for i, coord_i in enumerate(defect_coords):
            for j, coord_j in enumerate(defect_coords):
                if i >= j:
                    continue
                dist = abs(coord_i[0] - coord_j[0]) + abs(coord_i[1] - coord_j[1])  # Manhattan distance
                if dist <= 2:  # Adjacent within radius 2
                    adj[i].append(j)
                    adj[j].append(i)
                    
        return dict(adj)
    
    def _grow_clusters(self, uf: UnionFind, coords: List[Tuple], 
                       adj_map: Dict[int, List[int]], radius: int, 
                       corrected: Set[int]):
        """Grow clusters by merging connected components."""
        processed = set()
        for idx in range(len(coords)):
            if idx in corrected:
                continue
            parent_idx = uf.find(idx)
            neighbors = adj_map.get(idx, [])
            for neighbor in neighbors:
                if neighbor not in corrected and neighbor not in processed:
                    uf.union(parent_idx, neighbor)
            processed.add(idx)
    
    def _resolve_clusters(self, uf: UnionFind, uf_instance: UnionFind,
                          coords: List[Tuple], corrections: np.ndarray,
                          corrected: Set[int]) -> np.ndarray:
        """Check clusters for even parity and apply corrections."""
        new_corrections = np.zeros_like(corrections)
        
        # Group by cluster root
        cluster_members: Dict[int, List[int]] = defaultdict(list)
        for idx in range(len(coords)):
            if idx not in corrected:
                root = uf.find(idx)
                cluster_members[root].append(idx)
        
        # Apply minimal matching within each cluster
        for root, members in cluster_members.items():
            if self._is_even_parity(members):
                # Resolve this cluster: pair up defects minimally
                correction_chain = self._minimal_matching_correction(members, coords)
                new_corrections ^= correction_chain
                corrected.update(members)
                
        return new_corrections
    
    def _is_even_parity(self, member_indices: List[int]) -> bool:
        """Check if cluster has even parity (resolvable without boundary)."""
        return len(member_indices) % 2 == 0
    
    def _minimal_matching_correction(self, members: List[int], 
                                     coords: List[Tuple]) -> np.ndarray:
        """Compute minimal-weight chain connecting paired defects."""
        correction = np.zeros(self.n_physical_qubits, dtype=int)
        
        if len(members) < 2:
            return correction
            
        # Greedy matching: pair adjacent defects
        remaining = members.copy()
        while len(remaining) >= 2:
            i, j = remaining[0], remaining[1]
            # Compute shortest path between i-th and j-th defect
            path = self._shortest_path_between_coords(coords[i], coords[j])
            path_errors = self._path_to_physical_errors(path)
            correction ^= path_errors
            
            remaining.pop(0)
            remaining.pop(0)
            
        return correction
    
    def _shortest_path_between_coords(self, coord_a: Tuple[int, int], 
                                      coord_b: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Manhattan shortest path between two points."""
        path = [coord_a]
        curr_row, curr_col = coord_a
        target_row, target_col = coord_b
        
        while (curr_row, curr_col) != coord_b:
            if curr_row < target_row:
                curr_row += 1
            elif curr_row > target_row:
                curr_row -= 1
            elif curr_col < target_col:
                curr_col += 1
            else:
                curr_col -= 1
            path.append((curr_row, curr_col))
            
        return path
    
    def _path_to_physical_errors(self, path: List[Tuple[int, int]]) -> np.ndarray:
        """Convert defect path to physical qubit errors along that path."""
        errors = np.zeros(self.n_physical_qubits, dtype=int)
        
        for i in range(len(path) - 1):
            r1, c1 = path[i]
            r2, c2 = path[i+1]
            # Place error on edge midpoint (adjust based on lattice definition)
            mid_r, mid_c = ((r1+r2)//2, (c1+c2)//2)
            qubit_idx = min(mid_r * self.distance + mid_c, self.n_physical_qubits - 1)
            errors[qubit_idx] = 1
            
        return errors