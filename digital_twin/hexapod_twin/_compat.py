"""Python-version compatibility shims.

``mujoco/rendering/filament/renderer.py`` (MuJoCo 4.0.1) does
``from collections.abc import Buffer``. ``collections.abc.Buffer`` only exists
in Python >= 3.12 (PEP 688); the venv runs CPython 3.11, so importing the
Filament renderer would raise ``ImportError``. :func:`ensure_py311_compat`
installs a small ABC with the same ``isinstance``/``issubclass`` semantics the
renderer relies on (bytes-like objects and numpy arrays are buffers).

The shim is idempotent and is applied automatically when
``hexapod_twin.render`` is imported. Call it yourself before importing
``mujoco.studio`` or ``mujoco.rendering.filament`` anywhere else.
"""
from __future__ import annotations

import abc as _abc
import collections.abc as _cabc

_APPLIED = False


def ensure_py311_compat() -> bool:
    """Install ``collections.abc.Buffer`` if missing.

    Returns True if a shim was installed by this call (False if Python already
    has it or the shim was already installed).
    """
    global _APPLIED
    if hasattr(_cabc, "Buffer"):
        return False

    class Buffer(_abc.ABC):  # noqa: D401 - mirrors typing name
        """Backport of ``collections.abc.Buffer`` (PEP 688) for Python 3.11."""

        __slots__ = ()

        @classmethod
        def __subclasshook__(cls, C):
            if cls is not Buffer:
                return NotImplemented
            if issubclass(C, (bytes, bytearray, memoryview)):
                return True
            try:
                import numpy as _np
                if issubclass(C, _np.ndarray):
                    return True
            except Exception:  # pragma: no cover - numpy always present here
                pass
            if hasattr(C, "__buffer__"):
                return True
            return NotImplemented

    Buffer.__module__ = "collections.abc"
    Buffer.__qualname__ = "Buffer"
    _cabc.Buffer = Buffer
    _APPLIED = True
    return True


def shim_installed() -> bool:
    """True if :func:`ensure_py311_compat` had to install the backport."""
    return _APPLIED
