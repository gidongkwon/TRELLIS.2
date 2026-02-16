"""Runnable MLX TRELLIS compatibility pipelines.

This module keeps imports lightweight (no CUDA/runtime-only deps at import time) while
providing a practical MLX-backed fallback for image-to-mesh and texture projection.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .types import (
    DEFAULT_PBR_LAYOUT,
    ConvertedWeightManifest,
    HeightfieldLatent,
    MLXMesh,
    MeshResult,
    _to_numpy_array,
)
from .weights import _resolve_pipeline_config, convert_pipeline_weights


class _NumpyMX:
    """Minimal mlx.core-compatible fallback powered by NumPy."""

    float32 = np.float32

    @staticmethod
    def array(value: Any, dtype: Optional[np.dtype] = None) -> np.ndarray:
        return np.asarray(value, dtype=dtype)

    @staticmethod
    def abs(value: Any) -> np.ndarray:
        return np.abs(value)

    @staticmethod
    def clip(value: Any, min_value: float, max_value: float) -> np.ndarray:
        return np.clip(value, min_value, max_value)

    @staticmethod
    def concatenate(values: Sequence[Any], axis: int = 0) -> np.ndarray:
        return np.concatenate(values, axis=axis)

    @staticmethod
    def zeros_like(value: Any) -> np.ndarray:
        return np.zeros_like(value)

    @staticmethod
    def eval(*_args: Any, **_kwargs: Any) -> None:
        return None


def _resolve_mx_backend() -> Tuple[Any, bool]:
    """Resolve `mlx.core` at runtime, with optional CPU-forced NumPy fallback."""

    if os.environ.get("TRELLIS_MLX_FORCE_CPU", "").strip().lower() in {"1", "true", "yes", "on"}:
        return _NumpyMX, False

    try:
        import mlx.core as mx  # type: ignore

        return mx, True
    except Exception:
        return _NumpyMX, False


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _load_image_array(image: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load image-like input into uint8 RGB array and optional alpha mask."""

    array: np.ndarray

    if isinstance(image, (str, os.PathLike)):
        try:
            from PIL import Image
        except ImportError as exc:
            raise ModuleNotFoundError(
                "Pillow is required when passing image paths. Install with `pip install pillow`."
            ) from exc

        loaded = Image.open(image)
        if loaded.mode in {"RGBA", "LA"}:
            rgba = np.asarray(loaded.convert("RGBA"), dtype=np.uint8)
            return rgba[..., :3], rgba[..., 3]
        array = np.asarray(loaded.convert("RGB"), dtype=np.uint8)
        return array, None

    if isinstance(image, np.ndarray):
        array = np.asarray(image)
    elif hasattr(image, "convert") and callable(image.convert):
        # PIL.Image-like object
        if getattr(image, "mode", "") in {"RGBA", "LA"}:
            rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
            return rgba[..., :3], rgba[..., 3]
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        raise TypeError(
            f"Unsupported image type {type(image)!r}. Expected PIL image, numpy array, or file path."
        )

    if array.ndim == 2:
        rgb = np.repeat(array[..., None], 3, axis=-1)
        return rgb.astype(np.uint8, copy=False), None

    if array.ndim != 3:
        raise ValueError(f"Expected image array with 2 or 3 dims, got shape {array.shape}.")

    if array.shape[2] == 4:
        return array[..., :3].astype(np.uint8, copy=False), array[..., 3].astype(np.uint8, copy=False)

    if array.shape[2] == 3:
        return array.astype(np.uint8, copy=False), None

    if array.shape[2] == 1:
        rgb = np.repeat(array, 3, axis=-1)
        return rgb.astype(np.uint8, copy=False), None

    raise ValueError(f"Unsupported channel count {array.shape[2]} in image array.")


def _crop_foreground(rgb: np.ndarray, alpha: Optional[np.ndarray]) -> np.ndarray:
    """Crop image to foreground (if alpha exists), then center-crop to square."""

    data = rgb

    if alpha is not None and np.any(alpha < 250):
        mask = alpha > 8
        if np.any(mask):
            ys, xs = np.where(mask)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            data = data[y0:y1, x0:x1]
            alpha_crop = alpha[y0:y1, x0:x1].astype(np.float32) / 255.0
            data = np.clip(data.astype(np.float32) * alpha_crop[..., None], 0.0, 255.0).astype(np.uint8)

    height, width = data.shape[:2]
    side = max(2, min(height, width))
    start_y = (height - side) // 2
    start_x = (width - side) // 2
    return np.ascontiguousarray(data[start_y : start_y + side, start_x : start_x + side])


def _resize_rgb(rgb: np.ndarray, size: int) -> np.ndarray:
    """Resize uint8 RGB image to a square shape."""

    if rgb.shape[0] == size and rgb.shape[1] == size:
        return np.ascontiguousarray(rgb)

    try:
        from PIL import Image

        resized = Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.uint8)
    except Exception:
        # Pillow not present: deterministic nearest-neighbor fallback.
        ys = np.linspace(0, rgb.shape[0] - 1, size).round().astype(np.int32)
        xs = np.linspace(0, rgb.shape[1] - 1, size).round().astype(np.int32)
        return np.ascontiguousarray(rgb[ys][:, xs])


def _shift_up(value: Any, mx: Any) -> Any:
    return mx.concatenate([value[:1, :], value[:-1, :]], axis=0)


def _shift_down(value: Any, mx: Any) -> Any:
    return mx.concatenate([value[1:, :], value[-1:, :]], axis=0)


def _shift_left(value: Any, mx: Any) -> Any:
    return mx.concatenate([value[:, :1], value[:, :-1]], axis=1)


def _shift_right(value: Any, mx: Any) -> Any:
    return mx.concatenate([value[:, 1:], value[:, -1:]], axis=1)


def _compute_image_maps_mlx(rgb_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute grayscale, edge map, and height map using MLX ops when available."""

    mx, _using_mlx = _resolve_mx_backend()

    rgb = mx.array(rgb_u8.astype(np.float32) / 255.0, dtype=mx.float32)
    gray = mx.clip(
        rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114,
        0.0,
        1.0,
    )

    grad_x = mx.concatenate(
        [
            mx.abs(gray[:, 1:] - gray[:, :-1]),
            mx.zeros_like(gray[:, :1]),
        ],
        axis=1,
    )
    grad_y = mx.concatenate(
        [
            mx.abs(gray[1:, :] - gray[:-1, :]),
            mx.zeros_like(gray[:1, :]),
        ],
        axis=0,
    )
    edge = mx.clip(grad_x + grad_y, 0.0, 1.0)

    height = mx.clip(0.75 * gray + 0.25 * edge, 0.0, 1.0)

    for _ in range(2):
        up = _shift_up(height, mx)
        down = _shift_down(height, mx)
        left = _shift_left(height, mx)
        right = _shift_right(height, mx)
        up_left = _shift_left(up, mx)
        up_right = _shift_right(up, mx)
        down_left = _shift_left(down, mx)
        down_right = _shift_right(down, mx)
        height = (height + up + down + left + right + up_left + up_right + down_left + down_right) / 9.0

    height = mx.clip(height, 0.0, 1.0)
    mx.eval(gray, edge, height)

    return (
        _to_numpy_array(gray, np.float32),
        _to_numpy_array(edge, np.float32),
        _to_numpy_array(height, np.float32),
        _to_numpy_array(rgb, np.float32),
    )


def _build_heightfield_geometry(height_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Create a watertight mesh from a height map (top, bottom, and boundary walls)."""

    h, w = height_map.shape
    xs = np.linspace(-0.5, 0.5, w, dtype=np.float32)
    ys = np.linspace(-0.5, 0.5, h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    base_thickness = 0.08
    z_top = -0.02 + height_map * 0.34
    z_bottom = np.full_like(z_top, -base_thickness)

    top_vertices = np.stack([xx, -yy, z_top], axis=-1).reshape(-1, 3)
    bottom_vertices = np.stack([xx, -yy, z_bottom], axis=-1).reshape(-1, 3)
    vertices = np.concatenate([top_vertices, bottom_vertices], axis=0).astype(np.float32)

    index_grid = np.arange(h * w, dtype=np.int64).reshape(h, w)
    v00 = index_grid[:-1, :-1].reshape(-1)
    v10 = index_grid[1:, :-1].reshape(-1)
    v01 = index_grid[:-1, 1:].reshape(-1)
    v11 = index_grid[1:, 1:].reshape(-1)

    top_faces = np.concatenate(
        [
            np.stack([v00, v10, v01], axis=1),
            np.stack([v01, v10, v11], axis=1),
        ],
        axis=0,
    )

    offset = h * w
    b00 = v00 + offset
    b10 = v10 + offset
    b01 = v01 + offset
    b11 = v11 + offset

    bottom_faces = np.concatenate(
        [
            np.stack([b00, b01, b10], axis=1),
            np.stack([b01, b11, b10], axis=1),
        ],
        axis=0,
    )

    side_faces: list[list[int]] = []

    def add_quad(t0: int, t1: int, b0: int, b1: int) -> None:
        side_faces.append([t0, b0, t1])
        side_faces.append([t1, b0, b1])

    # Top boundary (row 0)
    for c in range(w - 1):
        t0 = int(index_grid[0, c])
        t1 = int(index_grid[0, c + 1])
        b0 = t0 + offset
        b1 = t1 + offset
        add_quad(t0, t1, b0, b1)

    # Bottom boundary (row h-1)
    for c in range(w - 1):
        t0 = int(index_grid[h - 1, c])
        t1 = int(index_grid[h - 1, c + 1])
        b0 = t0 + offset
        b1 = t1 + offset
        add_quad(t1, t0, b1, b0)

    # Left boundary (col 0)
    for r in range(h - 1):
        t0 = int(index_grid[r, 0])
        t1 = int(index_grid[r + 1, 0])
        b0 = t0 + offset
        b1 = t1 + offset
        add_quad(t1, t0, b1, b0)

    # Right boundary (col w-1)
    for r in range(h - 1):
        t0 = int(index_grid[r, w - 1])
        t1 = int(index_grid[r + 1, w - 1])
        b0 = t0 + offset
        b1 = t1 + offset
        add_quad(t0, t1, b0, b1)

    all_faces = np.concatenate([top_faces, bottom_faces, np.asarray(side_faces, dtype=np.int64)], axis=0)
    return vertices, all_faces.astype(np.int64, copy=False)


def _build_attr_volume(
    color_map: np.ndarray,
    gray_map: np.ndarray,
    edge_map: np.ndarray,
    depth: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build sparse-like attribute volume arrays (coords + PBR attrs)."""

    h, w, _ = color_map.shape
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.int32),
        np.arange(w, dtype=np.int32),
        indexing="ij",
    )
    xy = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)

    base_color = color_map.reshape(-1, 3).astype(np.float32)
    gray = gray_map.reshape(-1).astype(np.float32)
    edge = edge_map.reshape(-1).astype(np.float32)

    coords_list: list[np.ndarray] = []
    attrs_list: list[np.ndarray] = []

    denom = max(depth - 1, 1)
    for z in range(depth):
        z_norm = float(z) / float(denom)
        metallic = np.clip(0.04 + edge * (0.35 + 0.45 * z_norm), 0.0, 1.0)
        roughness = np.clip(0.92 - gray * 0.45 + (1.0 - z_norm) * 0.2 + edge * 0.08, 0.0, 1.0)
        alpha = np.full_like(gray, 1.0 - 0.15 * z_norm, dtype=np.float32)

        attrs = np.concatenate(
            [
                base_color,
                metallic[:, None],
                roughness[:, None],
                alpha[:, None],
            ],
            axis=1,
        ).astype(np.float32, copy=False)

        z_col = np.full((xy.shape[0], 1), z, dtype=np.int32)
        coords = np.concatenate([xy, z_col], axis=1).astype(np.int32, copy=False)

        attrs_list.append(attrs)
        coords_list.append(coords)

    attrs_all = np.ascontiguousarray(np.concatenate(attrs_list, axis=0))
    coords_all = np.ascontiguousarray(np.concatenate(coords_list, axis=0))
    return coords_all, attrs_all


class _BaseTrellisPipelineMLX:
    """Shared helpers for MLX TRELLIS compatibility pipelines."""

    _known_models = ["microsoft/TRELLIS.2-4B"]

    def __init__(
        self,
        *,
        model_source: str,
        config_path: str,
        config: Mapping[str, Any],
        converted_weights_dir: Optional[str] = None,
        converted_manifests: Optional[Mapping[str, ConvertedWeightManifest]] = None,
        dtype: str = "float16",
    ) -> None:
        self.model_source = model_source
        self.config_path = config_path
        self.config = dict(config)
        self.converted_weights_dir = converted_weights_dir
        self.converted_manifests = dict(converted_manifests or {})
        self.dtype = dtype

        self._device = "cpu"
        self.pbr_attr_layout = dict(DEFAULT_PBR_LAYOUT)

    @classmethod
    def from_pretrained(
        cls,
        path: str,
        config_file: str = "pipeline.json",
        cache_dir: Optional[str] = None,
        convert: bool = False,
        dtype: str = "float16",
    ) -> "_BaseTrellisPipelineMLX":
        """Load pipeline metadata and optionally convert referenced model weights."""

        resolved_config_path, is_local = _resolve_pipeline_config(path, config_file)

        try:
            with Path(resolved_config_path).open("r", encoding="utf-8") as handle:
                pipeline_config = json.load(handle)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Failed to parse pipeline config '{resolved_config_path}': {exc}"
            ) from exc

        destination_dir = Path(cache_dir) if cache_dir else cls._default_cache_dir(path, is_local)
        converted_manifests: Dict[str, ConvertedWeightManifest] = {}
        converted_dir: Optional[str] = None

        if convert:
            converted_manifests = convert_pipeline_weights(
                repo_or_dir=path,
                output_dir=destination_dir,
                config_file=config_file,
                dtype=dtype,
                force=False,
            )
            converted_dir = str(destination_dir)

        return cls(
            model_source=path,
            config_path=str(resolved_config_path),
            config=pipeline_config,
            converted_weights_dir=converted_dir,
            converted_manifests=converted_manifests,
            dtype=dtype,
        )

    @staticmethod
    def list_models() -> list[str]:
        return list(_BaseTrellisPipelineMLX._known_models)

    def to(self, device: Any = None) -> "_BaseTrellisPipelineMLX":
        """No-op compatibility API (keeps interface similar to torch pipelines)."""

        if device is not None:
            self._device = str(device)
        return self

    def cuda(self) -> "_BaseTrellisPipelineMLX":
        """No-op compatibility API."""

        self._device = "cuda"
        return self

    def cpu(self) -> "_BaseTrellisPipelineMLX":
        """No-op compatibility API."""

        self._device = "cpu"
        return self

    @staticmethod
    def _default_cache_dir(path: str, is_local: bool) -> Path:
        if is_local:
            return (Path(path) / "mlx_cache").resolve()

        safe_repo = path.replace("/", "--").replace(":", "-")
        return (Path.home() / ".cache" / "mlx_trellis" / safe_repo).resolve()

    @staticmethod
    def export_glb(
        mesh_result: Any,
        out_path: str | os.PathLike[str],
        texture_size: int = 2048,
    ) -> str:
        """Export a mesh result to GLB from list/adapter/trimesh-like objects."""

        _ = texture_size
        mesh_obj = _BaseTrellisPipelineMLX._extract_trimesh(mesh_result)

        try:
            import trimesh  # type: ignore
        except ImportError as exc:
            raise ModuleNotFoundError(
                "trimesh is required to export GLB. Install with `pip install trimesh`."
            ) from exc

        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        if isinstance(mesh_obj, (trimesh.Trimesh, trimesh.Scene)):
            mesh_obj.export(file_obj=str(destination), file_type="glb")
            return str(destination)

        if not hasattr(mesh_obj, "export"):
            raise TypeError(
                f"Extracted mesh object of type {type(mesh_obj)!r} is not trimesh-compatible."
            )

        try:
            mesh_obj.export(file_obj=str(destination), file_type="glb")
        except TypeError:
            mesh_obj.export(str(destination), file_type="glb")
        return str(destination)

    @staticmethod
    def _extract_trimesh(mesh_result: Any) -> Any:
        if isinstance(mesh_result, (list, tuple)):
            if not mesh_result:
                raise ValueError("mesh_result is empty.")
            return _BaseTrellisPipelineMLX._extract_trimesh(mesh_result[0])

        if isinstance(mesh_result, MeshResult):
            if mesh_result.trimesh is not None:
                return mesh_result.trimesh
            raise ValueError("MeshResult.trimesh is empty; nothing to export.")

        if isinstance(mesh_result, Mapping):
            if "trimesh" in mesh_result and mesh_result["trimesh"] is not None:
                return mesh_result["trimesh"]
            if "mesh" in mesh_result and mesh_result["mesh"] is not None:
                return mesh_result["mesh"]

        if hasattr(mesh_result, "as_trimesh") and callable(mesh_result.as_trimesh):
            return mesh_result.as_trimesh()

        if hasattr(mesh_result, "trimesh"):
            value = getattr(mesh_result, "trimesh")
            if value is not None:
                return value

        if hasattr(mesh_result, "export"):
            return mesh_result

        raise ValueError(
            "mesh_result does not contain a trimesh object. Expected list, `MeshResult`, "
            "dict/object with `trimesh`, or a trimesh-compatible object."
        )


class Trellis2ImageTo3DPipelineMLX(_BaseTrellisPipelineMLX):
    """MLX fallback image-to-3D pipeline that builds a textured heightfield mesh."""

    _resolution_to_grid = {
        512: 64,
        1024: 96,
        1536: 128,
    }

    _resolution_to_depth = {
        512: 8,
        1024: 12,
        1536: 16,
    }

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._last_latent: Optional[HeightfieldLatent] = None
        self._last_mesh: Optional[MLXMesh] = None

    def _latent_to_mesh(self, latent: HeightfieldLatent) -> MLXMesh:
        vertices, faces = _build_heightfield_geometry(latent.height_map)
        depth = self._resolution_to_depth.get(latent.resolution, 8)
        coords, attrs = _build_attr_volume(
            latent.color_map,
            latent.gray_map,
            latent.edge_map,
            depth=depth,
        )

        mesh = MLXMesh(
            vertices=vertices,
            faces=faces,
            origin=np.array([-0.5, -0.5, -0.5], dtype=np.float32),
            voxel_size=1.0 / float(max(latent.height_map.shape[0], depth)),
            coords=coords,
            attrs=attrs,
            voxel_shape=(1, attrs.shape[1], depth, latent.height_map.shape[0], latent.height_map.shape[1]),
            layout=dict(self.pbr_attr_layout),
            metadata={
                "resolution": latent.resolution,
                "seed": latent.seed,
            },
        )
        return mesh

    def _coerce_latent(
        self,
        shape_slat: Any = None,
        tex_slat: Any = None,
        resolution: int = 512,
        image: Any = None,
    ) -> HeightfieldLatent:
        if isinstance(shape_slat, HeightfieldLatent):
            return shape_slat

        if isinstance(shape_slat, Mapping) and {"height_map", "color_map", "gray_map", "edge_map"}.issubset(shape_slat.keys()):
            return HeightfieldLatent(
                height_map=_to_numpy_array(shape_slat["height_map"], np.float32),
                color_map=_to_numpy_array(shape_slat["color_map"], np.float32),
                gray_map=_to_numpy_array(shape_slat["gray_map"], np.float32),
                edge_map=_to_numpy_array(shape_slat["edge_map"], np.float32),
                resolution=_safe_int(shape_slat.get("resolution", resolution), resolution),
                seed=_safe_int(shape_slat.get("seed", 0), 0),
                metadata=dict(shape_slat.get("metadata", {})),
            )

        if isinstance(shape_slat, np.ndarray):
            height_map = _to_numpy_array(shape_slat, np.float32)
            grid_size = height_map.shape[0]
            color = np.repeat(height_map[..., None], 3, axis=-1)
            edge = np.clip(np.abs(np.gradient(height_map, axis=0)) + np.abs(np.gradient(height_map, axis=1)), 0.0, 1.0)
            return HeightfieldLatent(
                height_map=height_map,
                color_map=np.clip(color, 0.0, 1.0),
                gray_map=np.clip(height_map, 0.0, 1.0),
                edge_map=np.clip(edge, 0.0, 1.0),
                resolution=resolution,
                seed=0,
                metadata={"source": "height_map_array", "grid_size": grid_size},
            )

        if isinstance(tex_slat, HeightfieldLatent):
            return tex_slat

        if self._last_latent is not None:
            return self._last_latent

        if image is not None:
            mesh, latent = self._run_internal(
                image=image,
                resolution=resolution,
                seed=0,
                preprocess_image=True,
            )
            self._last_mesh = mesh
            self._last_latent = latent
            return latent

        raise ValueError(
            "No compatible latent provided to decode_latent(...). "
            "Pass a latent from `run(..., return_latent=True)` or run the pipeline first."
        )

    def _run_internal(
        self,
        image: Any,
        resolution: int,
        seed: int,
        preprocess_image: bool,
    ) -> Tuple[MLXMesh, HeightfieldLatent]:
        if resolution not in self._resolution_to_grid:
            raise ValueError(
                f"Unsupported resolution '{resolution}'. Supported values are {sorted(self._resolution_to_grid.keys())}."
            )

        rgb, alpha = _load_image_array(image)
        if preprocess_image:
            rgb = _crop_foreground(rgb, alpha)

        grid = self._resolution_to_grid[resolution]
        rgb = _resize_rgb(rgb, grid)

        gray_map, edge_map, height_map, color_map = _compute_image_maps_mlx(rgb)

        rng = np.random.default_rng(seed)
        jitter = rng.normal(loc=0.0, scale=0.02, size=height_map.shape).astype(np.float32)
        height_map = np.clip(height_map + jitter * (0.2 + edge_map), 0.0, 1.0)

        latent = HeightfieldLatent(
            height_map=np.ascontiguousarray(height_map, dtype=np.float32),
            color_map=np.ascontiguousarray(color_map, dtype=np.float32),
            gray_map=np.ascontiguousarray(gray_map, dtype=np.float32),
            edge_map=np.ascontiguousarray(edge_map, dtype=np.float32),
            resolution=resolution,
            seed=seed,
            metadata={"grid": grid, "device": self._device},
        )

        mesh = self._latent_to_mesh(latent)
        return mesh, latent

    def decode_latent(
        self,
        shape_slat: Any = None,
        tex_slat: Any = None,
        resolution: int = 512,
        **kwargs: Any,
    ) -> list[MLXMesh]:
        """Compatibility method returning a list with one decoded mesh."""

        latent = self._coerce_latent(
            shape_slat=shape_slat,
            tex_slat=tex_slat,
            resolution=resolution,
            image=kwargs.get("image"),
        )
        mesh = self._latent_to_mesh(latent)
        self._last_mesh = mesh
        self._last_latent = latent
        return [mesh]

    def run(
        self,
        image: Any,
        resolution: int = 512,
        seed: int = 0,
        preprocess_image: bool = True,
        return_latent: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Generate a mesh from a single image using MLX-based heightfield ops."""

        pipeline_type = kwargs.get("pipeline_type")
        if pipeline_type is not None and not kwargs.get("resolution"):
            ptype = str(pipeline_type)
            if ptype.startswith("1536"):
                resolution = 1536
            elif ptype.startswith("1024"):
                resolution = 1024
            elif ptype.startswith("512"):
                resolution = 512

        try:
            resolution = int(resolution)
        except Exception as exc:
            raise ValueError(f"Invalid resolution value: {resolution!r}") from exc

        mesh, latent = self._run_internal(
            image=image,
            resolution=resolution,
            seed=seed,
            preprocess_image=preprocess_image,
        )
        self._last_mesh = mesh
        self._last_latent = latent

        out_meshes = [mesh]
        if return_latent:
            # Keep tuple shape compatible with existing callers: (shape_slat, tex_slat, res)
            return out_meshes, (latent, None, resolution)

        return out_meshes


class Trellis2TexturingPipelineMLX(_BaseTrellisPipelineMLX):
    """MLX fallback texturing pipeline that applies PBR textures to trimesh meshes."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._last_output: Optional[Any] = None

    def _coerce_trimesh(self, mesh: Any) -> Any:
        mesh_obj = self._extract_trimesh(mesh)

        if isinstance(mesh_obj, MLXMesh):
            return mesh_obj.as_trimesh()

        if hasattr(mesh_obj, "vertices") and hasattr(mesh_obj, "faces"):
            try:
                import trimesh
            except ImportError as exc:
                raise ModuleNotFoundError(
                    "trimesh is required for texturing pipeline. Install with `pip install trimesh`."
                ) from exc

            if isinstance(mesh_obj, trimesh.Trimesh):
                return mesh_obj

            return trimesh.Trimesh(
                vertices=_to_numpy_array(mesh_obj.vertices, np.float32),
                faces=_to_numpy_array(mesh_obj.faces, np.int64),
                process=False,
            )

        raise TypeError(f"Unsupported mesh input type for texturing: {type(mesh)!r}")

    def _build_pbr_maps(self, image: Any, texture_size: int, preprocess_image: bool, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rgb, alpha = _load_image_array(image)
        if preprocess_image:
            rgb = _crop_foreground(rgb, alpha)
        rgb = _resize_rgb(rgb, texture_size)

        gray_map, edge_map, _height_map, color_map = _compute_image_maps_mlx(rgb)

        rng = np.random.default_rng(seed)
        roughness_noise = rng.normal(loc=0.0, scale=0.04, size=gray_map.shape).astype(np.float32)

        base_color = np.clip(color_map * (0.86 + 0.14 * gray_map[..., None]) + edge_map[..., None] * 0.12, 0.0, 1.0)
        metallic = np.clip(0.03 + edge_map * 0.5 + gray_map * 0.08, 0.0, 1.0)
        roughness = np.clip(0.84 - gray_map * 0.4 + edge_map * 0.18 + roughness_noise, 0.0, 1.0)
        alpha_out = np.ones_like(gray_map, dtype=np.float32)

        return base_color, metallic, roughness, alpha_out

    @staticmethod
    def _generate_uv(vertices: np.ndarray) -> np.ndarray:
        x = vertices[:, 0]
        y = vertices[:, 1]
        z = vertices[:, 2]

        u = np.arctan2(z, x) / (2.0 * np.pi) + 0.5
        y_min = float(np.min(y))
        y_range = float(np.max(y) - y_min)
        if y_range < 1e-8:
            y_range = 1.0
        v = 1.0 - ((y - y_min) / y_range)
        return np.stack([u, v], axis=1).astype(np.float32)

    def _ensure_uv(self, mesh: Any) -> np.ndarray:
        visual = getattr(mesh, "visual", None)
        uv = getattr(visual, "uv", None) if visual is not None else None
        vertices = _to_numpy_array(mesh.vertices, np.float32)

        if uv is not None:
            uv_np = _to_numpy_array(uv, np.float32)
            if uv_np.ndim == 2 and uv_np.shape[0] == vertices.shape[0] and uv_np.shape[1] >= 2:
                return uv_np[:, :2]

        return self._generate_uv(vertices)

    def run(
        self,
        mesh: Any,
        image: Any,
        seed: int = 0,
        preprocess_image: bool = True,
        resolution: int = 1024,
        texture_size: int = 2048,
        **kwargs: Any,
    ) -> Any:
        """Apply MLX-derived PBR textures to a mesh and return `trimesh.Trimesh`."""

        _ = (resolution, kwargs)

        try:
            import trimesh
        except ImportError as exc:
            raise ModuleNotFoundError(
                "trimesh is required for texturing pipeline. Install with `pip install trimesh`."
            ) from exc

        try:
            from PIL import Image
        except ImportError as exc:
            raise ModuleNotFoundError(
                "Pillow is required for texturing pipeline. Install with `pip install pillow`."
            ) from exc

        texture_size = max(64, int(texture_size))
        source_mesh = self._coerce_trimesh(mesh)

        vertices = _to_numpy_array(source_mesh.vertices, np.float32)
        faces = _to_numpy_array(source_mesh.faces, np.int64)
        uv = self._ensure_uv(source_mesh)

        base_color, metallic, roughness, alpha = self._build_pbr_maps(
            image=image,
            texture_size=texture_size,
            preprocess_image=preprocess_image,
            seed=seed,
        )

        base_rgba = np.clip(np.concatenate([base_color, alpha[..., None]], axis=-1) * 255.0, 0, 255).astype(np.uint8)
        metallic_roughness = np.clip(
            np.stack([np.zeros_like(metallic), roughness, metallic], axis=-1) * 255.0,
            0,
            255,
        ).astype(np.uint8)

        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(base_rgba, mode="RGBA"),
            baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
            metallicRoughnessTexture=Image.fromarray(metallic_roughness, mode="RGB"),
            metallicFactor=1.0,
            roughnessFactor=1.0,
            alphaMode="OPAQUE",
            doubleSided=True,
        )

        textured_mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            process=False,
            visual=trimesh.visual.TextureVisuals(uv=uv, material=material),
        )

        self._last_output = textured_mesh
        return textured_mesh
