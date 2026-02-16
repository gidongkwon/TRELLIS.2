import importlib
import os
from typing import Callable

__attributes = {
    "Trellis2ImageTo3DPipeline": "trellis2_image_to_3d",
    "Trellis2TexturingPipeline": "trellis2_texturing",
}

__mlx_attributes = {
    "Trellis2ImageTo3DPipeline": "Trellis2ImageTo3DPipelineMLX",
    "Trellis2TexturingPipeline": "Trellis2TexturingPipelineMLX",
}

__valid_backends = {"auto", "cuda", "mlx", "cpu"}
__submodules = ['samplers', 'rembg']

__all__ = list(__attributes.keys()) + __submodules


def _is_cuda_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    return torch.cuda.is_available()


def _is_mlx_available() -> bool:
    try:
        importlib.import_module("mlx")
        importlib.import_module("mlx_trellis")
    except Exception:
        return False
    return True


def _backend_probe(name: str) -> bool:
    probes: dict[str, Callable[[], bool]] = {
        "cuda": _is_cuda_available,
        "mlx": _is_mlx_available,
    }
    probe = probes.get(name)
    return True if probe is None else probe()


def get_backend() -> str:
    """
    Resolve backend from TRELLIS_BACKEND.

    Supported values:
    - auto: choose cuda -> mlx -> cpu
    - cuda: force CUDA pipeline classes
    - mlx: force MLX pipeline classes
    - cpu: force non-MLX pipeline classes on CPU
    """
    backend = os.environ.get("TRELLIS_BACKEND", "auto").strip().lower()
    if backend not in __valid_backends:
        raise ValueError(
            f"Invalid TRELLIS_BACKEND='{backend}'. "
            f"Expected one of {sorted(__valid_backends)}."
        )

    if backend == "auto":
        if _backend_probe("cuda"):
            return "cuda"
        if _backend_probe("mlx"):
            return "mlx"
        return "cpu"

    if backend == "mlx" and not _backend_probe("mlx"):
        raise RuntimeError(
            "TRELLIS_BACKEND=mlx requested, but MLX runtime is unavailable. "
            "Install `mlx` and ensure `mlx_trellis` is importable."
        )

    if backend == "cuda" and not _backend_probe("cuda"):
        raise RuntimeError(
            "TRELLIS_BACKEND=cuda requested, but CUDA is unavailable."
        )

    return backend


def _resolve_pipeline_class(name: str):
    if name not in __attributes:
        raise AttributeError(f"module {__name__} has no attribute {name}")

    backend = get_backend()
    if backend == "mlx":
        mlx_name = __mlx_attributes.get(name)
        if mlx_name is not None:
            module = importlib.import_module("mlx_trellis")
            try:
                return getattr(module, mlx_name)
            except AttributeError as exc:
                raise AttributeError(
                    f"module 'mlx_trellis' has no attribute {mlx_name!r}"
                ) from exc

    module_name = __attributes[name]
    module = importlib.import_module(f".{module_name}", __name__)
    return getattr(module, name)


def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            globals()[name] = _resolve_pipeline_class(name)
        elif name in __submodules:
            module = importlib.import_module(f".{name}", __name__)
            globals()[name] = module
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]


def from_pretrained(path: str):
    """
    Load a pipeline from a model folder or a Hugging Face model hub.

    Args:
        path: The path to the model. Can be either local path or a Hugging Face model name.
    """
    import os
    import json
    is_local = os.path.exists(f"{path}/pipeline.json")

    if is_local:
        config_file = f"{path}/pipeline.json"
    else:
        from huggingface_hub import hf_hub_download
        config_file = hf_hub_download(path, "pipeline.json")

    with open(config_file, 'r') as f:
        config = json.load(f)
    pipeline_name = config['name']
    pipeline_cls = _resolve_pipeline_class(pipeline_name)
    return pipeline_cls.from_pretrained(path)


# For PyLance
if __name__ == '__main__':
    from . import samplers, rembg
    from .trellis2_image_to_3d import Trellis2ImageTo3DPipeline
    from .trellis2_texturing import Trellis2TexturingPipeline
