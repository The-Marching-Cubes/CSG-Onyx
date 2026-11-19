"""Qt widget that raymarches an SDF on the GPU with WebGPU.

Usage:
    view = ViewportWidget()
    error = view.set_sdf(wgsl_source_defining_map)   # None on success

Controls:
    Left drag           orbit
    Right/middle drag   pan
    Wheel               zoom
    Home                reset view
"""

import struct

import wgpu
from rendercanvas.pyside6 import QRenderWidget

from .camera import OrbitCamera
from .shaders import (
    DEMO_SDF,
    FLAG_GRID,
    FLAG_SRGB,
    UNIFORM_SIZE,
    build_shader,
)

BUTTON_LEFT = 1
BUTTON_RIGHT = 2
BUTTON_MIDDLE = 3


class ViewportWidget(QRenderWidget):
    def __init__(self, parent=None):
        super().__init__(parent, update_mode="ondemand", max_fps=60)

        self.camera = OrbitCamera()
        self.show_grid = True
        self._drag_button = None
        self._last_pos = (0.0, 0.0)

        self._init_gpu()
        self.set_sdf(DEMO_SDF)

        self.add_event_handler(
            self._on_pointer, "pointer_down", "pointer_move", "pointer_up"
        )
        self.add_event_handler(self._on_wheel, "wheel")
        self.add_event_handler(self._on_key, "key_down")
        self.add_event_handler(self._on_key, "key_up")
        self.request_draw(self._draw)

    # ---- public API -----------------------------------------------------

    def set_sdf(self, sdf_source: str) -> str | None:
        """Compile a new scene. Returns an error message, or None on success.

        On failure the previous scene keeps rendering, so a bad script
        never blanks or crashes the viewport.
        """
        try:
            pipeline = self._create_pipeline(build_shader(sdf_source))
        except Exception as error:  # wgpu raises on WGSL compile/validation errors
            return str(error)
        self._pipeline = pipeline
        self.request_draw()
        return None

    def reset_view(self) -> None:
        self.camera.reset()
        self.request_draw()

    def frame(self, center, radius) -> None:
        """Zoom to fit a bounding sphere. Reset View comes back to this too."""
        self.camera.frame(center, radius)
        self.request_draw()

    def set_home(self, center, radius) -> None:
        """Change what Reset View goes back to without moving the camera."""
        self.camera.set_home(center, radius)

    def set_grid_visible(self, visible: bool) -> None:
        self.show_grid = visible
        self.request_draw()

    # ---- GPU setup ------------------------------------------------------

    def _init_gpu(self):
        self._adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        self._device = self._adapter.request_device_sync()

        self._context = self.get_wgpu_context()
        self._format = self._context.get_preferred_format(self._adapter)
        self._context.configure(device=self._device, format=self._format)

        self._uniform_buffer = self._device.create_buffer(
            size=UNIFORM_SIZE,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self._bind_group_layout = self._device.create_bind_group_layout(
            entries=[
                {
                    "binding": 0,
                    "visibility": wgpu.ShaderStage.FRAGMENT,
                    "buffer": {"type": wgpu.BufferBindingType.uniform},
                }
            ]
        )
        self._bind_group = self._device.create_bind_group(
            layout=self._bind_group_layout,
            entries=[
                {
                    "binding": 0,
                    "resource": {
                        "buffer": self._uniform_buffer,
                        "offset": 0,
                        "size": UNIFORM_SIZE,
                    },
                }
            ],
        )
        self._pipeline_layout = self._device.create_pipeline_layout(
            bind_group_layouts=[self._bind_group_layout]
        )

    def _create_pipeline(self, wgsl: str):
        module = self._device.create_shader_module(code=wgsl)
        return self._device.create_render_pipeline(
            layout=self._pipeline_layout,
            vertex={"module": module, "entry_point": "vs_main"},
            fragment={
                "module": module,
                "entry_point": "fs_main",
                "targets": [{"format": self._format}],
            },
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )

    # ---- drawing --------------------------------------------------------

    def _write_uniforms(self, width: int, height: int):
        cam = self.camera
        pos, fwd, right, up = cam.basis()
        flags = (FLAG_GRID if self.show_grid else 0) | (
            FLAG_SRGB if self._format.endswith("srgb") else 0
        )
        far = max(cam.distance * 50.0, 100.0)
        data = struct.pack(
            "20f",
            *pos, cam.tan_half_fov,
            *fwd, width / max(height, 1),
            *right, cam.distance,
            *up, 0.0,
            float(width), float(height), far, float(flags),
        )
        self._device.queue.write_buffer(self._uniform_buffer, 0, data)

    def _draw(self):
        texture = self._context.get_current_texture()
        width, height = texture.size[0], texture.size[1]
        self._write_uniforms(width, height)

        encoder = self._device.create_command_encoder()
        rpass = encoder.begin_render_pass(
            color_attachments=[
                {
                    "view": texture.create_view(),
                    "clear_value": (0, 0, 0, 1),
                    "load_op": wgpu.LoadOp.clear,
                    "store_op": wgpu.StoreOp.store,
                }
            ]
        )
        rpass.set_pipeline(self._pipeline)
        rpass.set_bind_group(0, self._bind_group)
        rpass.draw(3)
        rpass.end()
        self._device.queue.submit([encoder.finish()])

    # ---- input ----------------------------------------------------------

    def _on_pointer(self, event):
        kind = event["event_type"]
        pos = (event["x"], event["y"])

        if kind == "pointer_down":
            self._drag_button = event["button"]
            self._last_pos = pos
            return
        if kind == "pointer_up":
            self._drag_button = None
            return

        # pointer_move
        if self._drag_button is None:
            return
        dx = pos[0] - self._last_pos[0]
        dy = pos[1] - self._last_pos[1]
        self._last_pos = pos

        if self._drag_button == BUTTON_LEFT:
            if "Shift" in event.get("modifiers", ()):
                self.camera.pan(dx, dy, self.get_logical_size()[1])
            else:
                self.camera.orbit(dx, dy)
        elif self._drag_button in (BUTTON_RIGHT, BUTTON_MIDDLE):
            self.camera.pan(dx, dy, self.get_logical_size()[1])
        self.request_draw()

    def _on_wheel(self, event):
        self.camera.zoom(event["dy"])
        self.request_draw()

    def _on_key(self, event):
        if event["key"] == "Home":
            self.reset_view()