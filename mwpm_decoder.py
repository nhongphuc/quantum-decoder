
"""Minimum-weight perfect-matching decoder for the rotated planar code."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pymatching

from union_find_decoder import UnionFindDecoder


class MWPMDecoder:
    """CSS MWPM decoder using PyMatching."""

    def __init__(self, distance: int):
        # Reuse the existing implementation's validated code geometry.
        geometry = UnionFindDecoder(distance)

        self.distance = geometry.distance
        self.n_physical_qubits = geometry.n_physical_qubits
        self.n_x_stabilizers = geometry.n_x_stabilizers
        self.n_z_stabilizers = geometry.n_z_stabilizers

        self.H_X = geometry.H_X
        self.H_Z = geometry.H_Z
        self.h_x = self.H_X
        self.h_z = self.H_Z

        self.logical_x = geometry.logical_x
        self.logical_z = geometry.logical_z

        # Each column represents one data-qubit error mechanism.
        # One check endpoint means a boundary edge; two mean an
        # ordinary edge between stabilizer checks.
        self._matching_x = pymatching.Matching.from_check_matrix(
            self.H_Z
        )
        self._matching_z = pymatching.Matching.from_check_matrix(
            self.H_X
        )

    @staticmethod
    def _validate_syndrome(
        syndrome: Iterable[int],
        expected_length: int,
        name: str,
    ) -> np.ndarray:
        return UnionFindDecoder._validate_syndrome(
            syndrome, expected_length, name
        )

    def decode_x(self, syndrome_z: Iterable[int]) -> np.ndarray:
        """Return an X recovery for a Z-stabilizer syndrome."""
        syndrome = self._validate_syndrome(
            syndrome_z, self.n_z_stabilizers, "syndrome_z"
        )
        return np.asarray(
            self._matching_x.decode(syndrome), dtype=np.uint8
        )

    def decode_z(self, syndrome_x: Iterable[int]) -> np.ndarray:
        """Return a Z recovery for an X-stabilizer syndrome."""
        syndrome = self._validate_syndrome(
            syndrome_x, self.n_x_stabilizers, "syndrome_x"
        )
        return np.asarray(
            self._matching_z.decode(syndrome), dtype=np.uint8
        )

    def decode_pauli(
        self,
        syndrome_x: Iterable[int],
        syndrome_z: Iterable[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (recovery_x, recovery_z), like UnionFindDecoder."""
        return (
            self.decode_x(syndrome_z),
            self.decode_z(syndrome_x),
        )
