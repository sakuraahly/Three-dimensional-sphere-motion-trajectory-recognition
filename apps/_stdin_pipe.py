"""Monitor Windows child stdin without a blocking read on an empty pipe."""

from __future__ import annotations

import os
import time
from collections.abc import Callable


def watch_windows_stdin_pipe(on_chunk: Callable[[bytes], bool] | None = None) -> bool:
    """Wait for EOF or an accepted chunk. Return False for non-pipe inputs.

    In Windows subprocesses, a read started before any bytes are available can
    hang concurrent NumPy initialization. Poll the native handle and issue
    ReadFile only for bytes already available to this sole reader.
    """
    if os.name != "nt":
        return False

    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32")
    dword_ptr = ctypes.POINTER(wintypes.DWORD)
    kernel.GetStdHandle.argtypes = (wintypes.DWORD,)
    kernel.GetStdHandle.restype = wintypes.HANDLE
    kernel.GetFileType.argtypes = (wintypes.HANDLE,)
    kernel.GetFileType.restype = wintypes.DWORD
    kernel.PeekNamedPipe.argtypes = (
        wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
        dword_ptr, dword_ptr, dword_ptr,
    )
    kernel.PeekNamedPipe.restype = wintypes.BOOL
    kernel.ReadFile.argtypes = (
        wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, dword_ptr, ctypes.c_void_p,
    )
    kernel.ReadFile.restype = wintypes.BOOL

    handle = kernel.GetStdHandle(0xFFFFFFF6)  # STD_INPUT_HANDLE (-10)
    if not handle or handle == ctypes.c_void_p(-1).value:
        return False
    if kernel.GetFileType(handle) != 3:  # FILE_TYPE_PIPE
        return False

    available = wintypes.DWORD()
    received = wintypes.DWORD()
    buffer = ctypes.create_string_buffer(256)
    while kernel.PeekNamedPipe(handle, None, 0, None, ctypes.byref(available), None):
        if not available.value:
            time.sleep(0.05)
            continue
        count = min(available.value, len(buffer))
        if not kernel.ReadFile(handle, buffer, count, ctypes.byref(received), None) or not received.value:
            break
        if on_chunk is not None and on_chunk(buffer.raw[:received.value]):
            break
    return True
