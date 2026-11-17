"""Shared helper: compile WGSL with the real wgpu/naga compiler.

Tests that need it are skipped on machines without a usable GPU adapter.
"""
import functools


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
