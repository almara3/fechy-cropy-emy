"""Antibody variable-domain numbering with ANARCII (IMGT scheme).

Only used as a fallback when the SAbDab2 sequences cannot be located in a
chain. ANARCII numbers one domain per call, so chains with several domains
(scFv, diabodies) are numbered repeatedly on the remainder after each domain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

# IMGT CDR definitions
IMGT_CDRS = {"1": (27, 38), "2": (56, 65), "3": (105, 117)}


@dataclass
class Domain:
    chain_type: str  # H, K or L
    start: int  # 0-based, inclusive, in the numbered sequence
    end: int
    # IMGT number of each residue start..end
    imgt: list[int]

    def cdr_ranges(self) -> dict[str, tuple[int, int]]:
        """CDR number -> (start, end), 0-based inclusive positions in the sequence."""
        out = {}
        for cdr, (lo, hi) in IMGT_CDRS.items():
            idx = [self.start + i for i, n in enumerate(self.imgt) if lo <= n <= hi]
            if idx:
                out[cdr] = (min(idx), max(idx))
        return out


class Numberer(Protocol):
    def __call__(self, sequences: list[str]) -> list[list[Domain]]: ...


class AnarciiNumberer:
    """Finds all variable domains of each sequence with ANARCII."""

    # shorter remainders cannot hold another variable domain
    MIN_DOMAIN_LENGTH = 70

    def __init__(self, mode: str = "accuracy", cpu: bool = False, ncpu: int = -1):
        from anarcii import Anarcii

        # ncpu sets the torch thread count (-1: all cores)
        self._model = Anarcii(seq_type="antibody", mode=mode, cpu=cpu, ncpu=ncpu)

    def __call__(self, sequences: list[str]) -> list[list[Domain]]:
        return [self._domains(seq) for seq in sequences]

    def _domains(self, sequence: str) -> list[Domain]:
        domains: list[Domain] = []
        offset = 0
        while len(sequence) - offset >= self.MIN_DOMAIN_LENGTH:
            result = next(iter(self._model.number([sequence[offset:]]).values()))
            if result["chain_type"] not in ("H", "K", "L") or result["query_start"] is None:
                break
            start, end = result["query_start"], result["query_end"]
            imgt = [num for (num, _ins), aa in result["numbering"] if aa != "-"]
            if len(imgt) == end - start + 1:
                domains.append(Domain(result["chain_type"], offset + start, offset + end, imgt))
            offset += end + 1
        return domains
