"""MLX-facing TRELLIS scaffolding and deterministic conversion helpers."""

from __future__ import annotations

import importlib

__attributes = {
    "Trellis2ImageTo3DPipelineMLX": ("pipeline", "Trellis2ImageTo3DPipelineMLX"),
    "Trellis2TexturingPipelineMLX": ("pipeline", "Trellis2TexturingPipelineMLX"),
    "compute_sha256": ("weights", "compute_sha256"),
    "convert_state_dict_to_numpy": ("weights", "convert_state_dict_to_numpy"),
    "convert_model_weights": ("weights", "convert_model_weights"),
    "convert_pipeline_weights": ("weights", "convert_pipeline_weights"),
    "DEFAULT_PBR_LAYOUT": ("types", "DEFAULT_PBR_LAYOUT"),
    "HeightfieldLatent": ("types", "HeightfieldLatent"),
    "MLXMesh": ("types", "MLXMesh"),
    "MeshResult": ("types", "MeshResult"),
    "ConvertedWeightManifest": ("types", "ConvertedWeightManifest"),
}

__all__ = list(__attributes.keys())


def __getattr__(name: str):
    """Lazy attribute loader to avoid importing optional runtime dependencies early."""

    if name not in __attributes:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = __attributes[name]
    module = importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
