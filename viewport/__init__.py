"""WebGPU viewport. Importing the package doesn't import Qt; only touching
ViewportWidget does, so viewport.shaders and viewport.camera work headless."""

from .camera import OrbitCamera

__all__ = ["OrbitCamera", "ViewportWidget"]


def __getattr__(name):
    if name == "ViewportWidget":
        from .widget import ViewportWidget
        return ViewportWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
