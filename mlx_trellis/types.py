"""Shared types for MLX TRELLIS conversion and lightweight runtime pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

DEFAULT_PBR_LAYOUT: Dict[str, slice] = {
    "base_color": slice(0, 3),
    "metallic": slice(3, 4),
    "roughness": slice(4, 5),
    "alpha": slice(5, 6),
}


def _to_numpy_array(value: Any, dtype: Optional[np.dtype] = None) -> np.ndarray:
    """Convert common tensor/array objects into a NumPy array."""

    if isinstance(value, np.ndarray):
        array = value
    else:
        raw = value
        if hasattr(raw, "detach") and callable(raw.detach):
            raw = raw.detach()
        if hasattr(raw, "cpu") and callable(raw.cpu):
            raw = raw.cpu()
        if hasattr(raw, "numpy") and callable(raw.numpy):
            raw = raw.numpy()
        array = np.asarray(raw)

    if dtype is not None and array.dtype != dtype:
        array = array.astype(dtype, copy=False)

    return np.ascontiguousarray(array)


def _to_torch_if_available(array: np.ndarray, *, integer: bool = False) -> Any:
    """Return torch tensor when torch is available, otherwise keep NumPy array."""

    try:
        import torch
    except Exception:
        return array

    tensor = torch.from_numpy(array)
    return tensor.int() if integer else tensor.float()


@dataclass(slots=True)
class MeshResult:
    """Container for mesh generation outputs.

    Attributes:
        trimesh: Optional trimesh-compatible object (for example ``trimesh.Trimesh``
            or ``trimesh.Scene``) that can be exported to GLB.
        metadata: Free-form metadata associated with this mesh result.
    """

    trimesh: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class HeightfieldLatent:
    """Latent representation used by the MLX heightfield fallback pipeline."""

    height_map: np.ndarray
    color_map: np.ndarray
    gray_map: np.ndarray
    edge_map: np.ndarray
    resolution: int
    seed: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MLXMesh:
    """Mesh adapter compatible with TRELLIS callers and trimesh export paths."""

    vertices: Any
    faces: Any
    origin: Any = field(default_factory=lambda: np.array([-0.5, -0.5, -0.5], dtype=np.float32))
    voxel_size: float = 1.0
    coords: Any = None
    attrs: Any = None
    voxel_shape: Any = None
    layout: Dict[str, slice] = field(default_factory=lambda: dict(DEFAULT_PBR_LAYOUT))
    visual: Any = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    _trimesh_cache: Optional[Any] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.vertices = _to_numpy_array(self.vertices, np.float32)
        self.faces = _to_numpy_array(self.faces, np.int64)
        self.origin = _to_numpy_array(self.origin, np.float32)

        if self.coords is None:
            self.coords = np.zeros((0, 3), dtype=np.int32)
        if self.attrs is None:
            self.attrs = np.zeros((0, 6), dtype=np.float32)

        coords_np = _to_numpy_array(self.coords, np.int32)
        attrs_np = _to_numpy_array(self.attrs, np.float32)

        # Keep torch tensors when torch exists to match legacy callers that expect torch.
        self.coords = _to_torch_if_available(coords_np, integer=True)
        self.attrs = _to_torch_if_available(attrs_np, integer=False)

    @property
    def trimesh(self) -> Any:
        return self.as_trimesh()

    def as_trimesh(self, *, force_rebuild: bool = False) -> Any:
        """Return a trimesh-compatible object built from stored vertices/faces."""

        if self._trimesh_cache is not None and not force_rebuild:
            return self._trimesh_cache

        try:
            import trimesh
        except ImportError as exc:
            raise ModuleNotFoundError(
                "trimesh is required for mesh export/manipulation. Install with `pip install trimesh`."
            ) from exc

        mesh = trimesh.Trimesh(
            vertices=_to_numpy_array(self.vertices, np.float32),
            faces=_to_numpy_array(self.faces, np.int64),
            process=False,
            visual=self.visual,
        )
        self._trimesh_cache = mesh
        return mesh

    def fill_holes(self, *_args: Any, **_kwargs: Any) -> "MLXMesh":
        """Compatibility helper matching TRELLIS mesh API."""

        mesh = self.as_trimesh(force_rebuild=True)
        try:
            mesh.fill_holes()
        except Exception:
            return self

        self.vertices = _to_numpy_array(mesh.vertices, np.float32)
        self.faces = _to_numpy_array(mesh.faces, np.int64)
        self.visual = getattr(mesh, "visual", self.visual)
        self._trimesh_cache = mesh
        return self

    def simplify(self, target: int = 1_000_000, **_kwargs: Any) -> "MLXMesh":
        """Simplify mesh if trimesh decimation backend is available."""

        if target <= 0:
            raise ValueError("target must be positive.")

        mesh = self.as_trimesh(force_rebuild=True)
        if len(mesh.faces) <= target:
            return self

        simplified = None
        for method_name in ("simplify_quadric_decimation", "simplify_quadratic_decimation"):
            method = getattr(mesh, method_name, None)
            if method is None:
                continue
            try:
                simplified = method(int(target))
                break
            except Exception:
                simplified = None

        if simplified is None:
            return self

        self.vertices = _to_numpy_array(simplified.vertices, np.float32)
        self.faces = _to_numpy_array(simplified.faces, np.int64)
        self.visual = getattr(simplified, "visual", self.visual)
        self._trimesh_cache = simplified
        return self

    def export(
        self,
        out_path: str | Path,
        file_type: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Export mesh through trimesh and return destination path."""

        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        mesh = self.as_trimesh()
        if file_type is None:
            mesh.export(str(destination), **kwargs)
        else:
            mesh.export(file_obj=str(destination), file_type=file_type, **kwargs)
        return str(destination)

    def to(self, *_args: Any, **_kwargs: Any) -> "MLXMesh":
        """No-op compatibility helper for torch-like `.to(...)` usage."""

        return self

    def cuda(self, *_args: Any, **_kwargs: Any) -> "MLXMesh":
        """No-op compatibility helper for torch-like `.cuda(...)` usage."""

        return self

    def cpu(self, *_args: Any, **_kwargs: Any) -> "MLXMesh":
        """No-op compatibility helper for torch-like `.cpu(...)` usage."""

        return self


@dataclass(slots=True)
class ConvertedWeightManifest:
    """Metadata describing one deterministic weight conversion artifact."""

    source_model_base: str
    source_weights_path: str
    output_weights_path: str
    source_weights_sha256: str
    output_weights_sha256: str
    dtype: str
    tensor_count: int
    parameter_count: int
    source_config_path: Optional[str] = None
