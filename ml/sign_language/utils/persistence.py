"""Atomic local/Drive file replacement and stable content fingerprints."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from contextlib import contextmanager


def fingerprint(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode()).hexdigest()


def atomic_write(path, writer):
    """Write beside the destination so replacement stays on the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(path, value):
    atomic_write(path, lambda stream: stream.write(json.dumps(value, indent=2, default=str).encode()))


@contextmanager
def atomic_array(path, shape, dtype):
    """Build a NumPy array on disk without retaining the full array in memory."""
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".npy")
    os.close(fd)
    try:
        array = np.lib.format.open_memmap(name, mode="w+", dtype=dtype, shape=shape)
        try:
            yield array
            array.flush()
        finally:
            array._mmap.close()
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
