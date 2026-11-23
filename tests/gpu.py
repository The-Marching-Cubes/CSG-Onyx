"""Shared helpers: the real wgpu/naga compiler and a GPU-or-skip decorator.

Tests that need a GPU are skipped on machines without a usable adapter.
A software adapter (Mesa lavapipe / llvmpipe) is enough.
"""
import functools
import unittest


@functools.cache
def device():
    try:
        import wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference="low-power")
        return adapter.request_device_sync()
    except Exception:
        return None


def compile_wgsl(code):
    """Raise if `code` isn't valid WGSL."""
    device().create_shader_module(code=code)


def needs_gpu(obj):
    return unittest.skipIf(device() is None, "no GPU adapter")(obj)


@functools.cache
def has_qt():
    try:
        import PySide6  # noqa: F401
        return True
    except ImportError:
        return False


def needs_qt(obj):
    return unittest.skipIf(not has_qt(), "PySide6 not installed")(obj)
