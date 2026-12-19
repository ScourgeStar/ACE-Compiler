"""Read-only BF16 weights for the independent NumPy reference.

Vectors are expanded eagerly. Matrices support the reference's row gathers,
ordered GEMV/GEMM row reads and transposed LM head. One block of FP32 rows
is shared across the entire model. The weight file must remain immutable.
"""

import math
import mmap
import operator

import numpy as np


_BLOCK_WORDS = 1 << 22  # 8 MiB on disk, 16 MiB as FP32


def _expand(words):
    return np.left_shift(words, 16, dtype=np.uint32).view(np.float32)


class MappedWeights:
    """Replace Reader for weight tensors only. Check pos == len(data) at EOF."""

    def __init__(self, path):
        with path.open("rb") as src:
            if not src.seek(0, 2):
                raise ValueError("truncated input at byte 0")
            self.data = mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        self._key = self._rows = None

    def _release(self, begin, end):
        # On Linux drop PTEs for consumed file pages. This works even while
        # other tensors retain their read-only views of the same mapping.
        if hasattr(mmap, "MADV_DONTNEED") and end - begin >= mmap.PAGESIZE:
            start = begin - begin % mmap.PAGESIZE
            self.data.madvise(mmap.MADV_DONTNEED, start, end - start)

    def bf(self, *shape):
        if len(shape) not in (1, 2) or min(shape) <= 0:
            raise ValueError("expected a vector or matrix with positive extents")
        count = math.prod(shape)
        end = self.pos + count * 2
        if end > len(self.data):
            raise ValueError(f"truncated input at byte {self.pos}, expected {end} bytes")
        words = np.frombuffer(self.data, "<u2", count, self.pos)
        # Validate even embedding rows the inputs never index. An all-ones
        # exponent is the BF16 encoding of infinity or NaN for either sign.
        for i in range(0, count, _BLOCK_WORDS):
            part = words[i:i + _BLOCK_WORDS]
            if np.any((part & 0x7f80) == 0x7f80):
                raise ValueError(f"non-finite BF16 array ending at byte {end}")
            if len(shape) == 2:
                self._release(self.pos + 2*i, self.pos + 2*(i + len(part)))
        offset, self.pos = self.pos, end
        if len(shape) == 1:
            return _expand(words)
        return _Matrix(self, words.reshape(shape), offset)


class _Matrix:
    def __init__(self, reader, words, offset):
        self._reader = reader
        self._words = words
        self._offset = offset
        self.shape = words.shape
        self._block = max(1, _BLOCK_WORDS // self.shape[1])

    def __len__(self):
        return self.shape[0]

    @property
    def T(self):
        return _Matrix(self._reader, self._words.T, self._offset)

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)):
            # Prompt/feedback embedding gathers use an array of token IDs.
            return _expand(self._words[index])
        i = operator.index(index)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError("weight row outside matrix")
        start = i // self._block * self._block
        key = (self._offset, self._words.strides, start)
        r = self._reader
        if r._key != key:
            # A block of transposed rows reads adjacent BF16 elements from
            # each vocab row, avoiding a full strided scan per hidden unit.
            block = self._words[start:start + self._block]
            r._rows = np.ascontiguousarray(_expand(block))
            r._key = key
            if self._words.flags.c_contiguous:
                begin = self._offset + start * self._words.strides[0]
                r._release(begin, begin + block.nbytes)
            elif start + len(block) == len(self):
                r._release(self._offset, self._offset + self._words.nbytes)
        return r._rows[i - start]
