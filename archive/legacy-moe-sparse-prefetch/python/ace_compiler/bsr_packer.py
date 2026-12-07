"""Pack dense/pruned BF16 weights into 64-Byte (16x2) ACE-BSR sub-blocks."""

from __future__ import annotations
import struct
from dataclasses import dataclass
import numpy as np


@dataclass
class ACEBSRMatrixBF16:
    rows_n: int
    cols_k: int
    block_ptr: np.ndarray    # uint32 [N // 16 + 1]
    k_pair_idx: np.ndarray   # uint16 [nnz_blocks]
    values_bf16: np.ndarray  # uint16 [nnz_blocks, 16, 2] (each row = 64 Bytes)

    @property
    def nnz_blocks(self) -> int:
        return int(self.k_pair_idx.shape[0])

    @property
    def block_sparsity(self) -> float:
        total = (self.rows_n // 16) * (self.cols_k // 2)
        return 1.0 - (self.nnz_blocks / max(total, 1))


def fp32_to_bf16_bits(arr_f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    bias = np.uint32(0x00007FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + bias) >> np.uint32(16)).astype(np.uint16)


def pack_bf16_to_ace_bsr(weight_nk_bf16: np.ndarray) -> ACEBSRMatrixBF16:
    """Pack `weight_nk_bf16` (uint16 BF16 bits, shape [N, K]) into 16x2 64B sub-blocks."""
    n, k = weight_nk_bf16.shape
    assert n % 16 == 0 and k % 2 == 0, f"Shape ({n}, {k}) must be divisible by (16, 2)"
    n_blocks = n // 16
    k_pairs = k // 2
    reshaped = weight_nk_bf16.reshape(n_blocks, 16, k_pairs, 2).transpose(0, 2, 1, 3)

    block_ptr = [0]
    k_indices = []
    subblocks = []
    for nb in range(n_blocks):
        for kp in range(k_pairs):
            blk = reshaped[nb, kp]  # [16, 2] uint16 = 64 Bytes
            # Ignore +/-0.0 in BF16 (0x0000 or 0x8000)
            if np.any((blk & np.uint16(0x7FFF)) != 0):
                k_indices.append(kp)
                subblocks.append(np.ascontiguousarray(blk, dtype=np.uint16))
        block_ptr.append(len(k_indices))

    values = (
        np.stack(subblocks, axis=0)
        if subblocks
        else np.zeros((0, 16, 2), dtype=np.uint16)
    )
    return ACEBSRMatrixBF16(
        rows_n=n,
        cols_k=k,
        block_ptr=np.asarray(block_ptr, dtype=np.uint32),
        k_pair_idx=np.asarray(k_indices, dtype=np.uint16),
        values_bf16=values,
    )
