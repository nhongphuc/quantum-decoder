"""Minimum-weight perfect-matching decoder for the rotated planar code.

PyMatching solves the two CSS decoding problems independently. The X-error
sector is matched against Z checks, and the Z-error sector against X checks.
"""
from __future__ import annotations
from typing import Iterable
import numpy as np
import pymatching
from union_find_decoder import UnionFindDecoder


class MWPMDecoder:
    """CSS MWPM decoder using PyMatching's sparse matching implementation."""

    def __init__(self, distance: int):
        geometry = UnionFindDecoder(distance)
        self.distance = geometry.distance
        self.n_physical_qubits = geometry.n_physical_qubits
        self.n_x_stabilizers = geometry.n_x_stabilizers
        self.n_z_stabilizers = geometry.n_z_stabilizers
        self.H_X, self.H_Z = geometry.H_X, geometry.H_Z
        self.h_x, self.h_z = self.H_X, self.H_Z
        self.logical_x, self.logical_z = geometry.logical_x, geometry.logical_z
        self._matching_x = pymatching.Matching.from_check_matrix(self.H_Z)
        self._matching_z = pymatching.Matching.from_check_matrix(self.H_X)

    @staticmethod
    def _validate_syndrome(syndrome: Iterable[int], length: int, name: str) -> np.ndarray:
        return UnionFindDecoder._validate_syndrome(syndrome, length, name)

    def decode_x(self, syndrome_z: Iterable[int]) -> np.ndarray:
        syndrome = self._validate_syndrome(syndrome_z, self.n_z_stabilizers, "syndrome_z")
        return np.asarray(self._matching_x.decode(syndrome), dtype=np.uint8)

    def decode_z(self, syndrome_x: Iterable[int]) -> np.ndarray:
        syndrome = self._validate_syndrome(syndrome_x, self.n_x_stabilizers, "syndrome_x")
        return np.asarray(self._matching_z.decode(syndrome), dtype=np.uint8)

    def decode_pauli(self, syndrome_x: Iterable[int], syndrome_z: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return (X correction, Z correction), matching UnionFindDecoder."""
        return self.decode_x(syndrome_z), self.decode_z(syndrome_x)
