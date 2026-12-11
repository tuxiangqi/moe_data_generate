"""Bound individual filesystem calls for raw capture arrays."""

import numpy as np

IO_BLOCK_BYTES = 256 * 1024


def read_array(handle, array: np.ndarray) -> None:
    if not array.size:
        return
    data = memoryview(array).cast("B")
    # Use the same small buffer for each syscall. NumPy's destination can
    # contain hundreds of MiB of untouched anonymous pages.
    scratch = memoryview(bytearray(min(len(data), IO_BLOCK_BYTES)))
    pos = 0
    while pos < len(data):
        count = handle.readinto(scratch[:min(len(scratch), len(data) - pos)])
        if not count:
            raise ValueError(f"Unexpected end of capture file: {handle.name}")
        data[pos:pos + count] = scratch[:count]
        pos += count


def write_array(handle, array: np.ndarray) -> None:
    if not array.size:
        return
    data = memoryview(np.ascontiguousarray(array)).cast("B")
    pos = 0
    while pos < len(data):
        count = handle.write(data[pos:pos + IO_BLOCK_BYTES])
        if not count:
            raise OSError(f"Could not write capture file: {handle.name}")
        pos += count
