"""Deterministic safetensors -> NumPy conversion helpers for MLX workflows."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple
import zipfile

import numpy as np

from .types import ConvertedWeightManifest


def compute_sha256(path: str | os.PathLike[str]) -> str:
    """Compute the SHA256 digest for a file path.

    Args:
        path: File path to hash.

    Returns:
        Lowercase hex SHA256 digest.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        IsADirectoryError: If ``path`` points to a directory.
    """

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Cannot hash missing file: {file_path}")
    if file_path.is_dir():
        raise IsADirectoryError(f"Expected file path, got directory: {file_path}")

    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def convert_state_dict_to_numpy(
    state_dict: Mapping[str, Any],
    dtype: str = "float16",
) -> Dict[str, np.ndarray]:
    """Convert a state dict to contiguous NumPy arrays in deterministic key order.

    Floating tensors are cast to ``dtype``. Non-floating tensors preserve their
    original dtype.

    Args:
        state_dict: Mapping of parameter names to tensor-like values.
        dtype: Floating-point target dtype for floating tensors.

    Returns:
        ``dict[str, np.ndarray]`` sorted by tensor name.

    Raises:
        TypeError: If a value cannot be converted to ``np.ndarray``.
        ValueError: If ``dtype`` is unsupported.
    """

    target_dtype = _normalize_float_dtype(dtype)
    converted: Dict[str, np.ndarray] = {}

    for key in sorted(state_dict.keys()):
        raw_value = state_dict[key]
        array = _to_numpy_array(raw_value, key)

        if array.dtype.kind == "f" and array.dtype != target_dtype:
            array = array.astype(target_dtype, copy=False)

        converted[key] = np.ascontiguousarray(array)

    return converted


def convert_model_weights(
    model_base_path: str,
    output_dir: str | os.PathLike[str],
    dtype: str = "float16",
    force: bool = False,
) -> ConvertedWeightManifest:
    """Convert one model's ``.safetensors`` file into deterministic ``.npz``.

    ``model_base_path`` can be either:
    1. A local base path (for example ``/path/to/model``) with
       ``/path/to/model.safetensors``.
    2. A local ``.safetensors`` file path.
    3. A Hugging Face model reference using
       ``<repo_id>/<subpath_model_base>`` (for example
       ``microsoft/TRELLIS.2-4B/models/foo``).

    Args:
        model_base_path: Local or Hugging Face model base reference.
        output_dir: Directory to place converted ``.npz`` files.
        dtype: Target float dtype (for floating tensors only).
        force: Overwrite existing conversion output.

    Returns:
        Conversion metadata manifest.
    """

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    source_weights_path, source_config_path = _resolve_model_files(model_base_path)
    source_sha = compute_sha256(source_weights_path)

    out_name = _stable_output_stem(model_base_path)
    output_weights_path = target_dir / f"{out_name}.npz"

    if output_weights_path.exists() and not force:
        tensor_count, parameter_count = _read_npz_stats(output_weights_path)
        return ConvertedWeightManifest(
            source_model_base=model_base_path,
            source_weights_path=str(source_weights_path),
            source_config_path=str(source_config_path) if source_config_path else None,
            output_weights_path=str(output_weights_path),
            source_weights_sha256=source_sha,
            output_weights_sha256=compute_sha256(output_weights_path),
            dtype=str(_normalize_float_dtype(dtype)),
            tensor_count=tensor_count,
            parameter_count=parameter_count,
        )

    state_dict = _load_safetensors_numpy(source_weights_path)
    converted = convert_state_dict_to_numpy(state_dict, dtype=dtype)
    _save_deterministic_npz(output_weights_path, converted)

    return ConvertedWeightManifest(
        source_model_base=model_base_path,
        source_weights_path=str(source_weights_path),
        source_config_path=str(source_config_path) if source_config_path else None,
        output_weights_path=str(output_weights_path),
        source_weights_sha256=source_sha,
        output_weights_sha256=compute_sha256(output_weights_path),
        dtype=str(_normalize_float_dtype(dtype)),
        tensor_count=len(converted),
        parameter_count=sum(int(array.size) for array in converted.values()),
    )


def convert_pipeline_weights(
    repo_or_dir: str,
    output_dir: str | os.PathLike[str],
    config_file: str = "pipeline.json",
    dtype: str = "float16",
    force: bool = False,
) -> Dict[str, ConvertedWeightManifest]:
    """Convert every model referenced by a pipeline config to deterministic ``.npz``.

    Args:
        repo_or_dir: Local folder containing ``config_file`` or Hugging Face repo ID.
        output_dir: Destination folder for converted artifacts.
        config_file: Pipeline config filename (for example ``pipeline.json``).
        dtype: Target float dtype for floating tensors.
        force: Re-convert and overwrite existing outputs.

    Returns:
        Mapping from pipeline model key to conversion manifest.

    Raises:
        FileNotFoundError: If local config is missing.
        ValueError: If pipeline config does not contain ``args.models``.
    """

    pipeline_config_path, is_local = _resolve_pipeline_config(repo_or_dir, config_file)

    with Path(pipeline_config_path).open("r", encoding="utf-8") as handle:
        pipeline_config = json.load(handle)

    models = pipeline_config.get("args", {}).get("models")
    if not isinstance(models, Mapping) or not models:
        raise ValueError(
            f"Invalid pipeline config '{pipeline_config_path}': expected non-empty 'args.models' mapping."
        )

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    manifests: Dict[str, ConvertedWeightManifest] = {}
    for model_key in sorted(models.keys()):
        model_ref = models[model_key]
        if not isinstance(model_ref, str) or not model_ref.strip():
            raise ValueError(
                f"Invalid model reference for '{model_key}' in {pipeline_config_path}: {model_ref!r}"
            )

        if is_local:
            model_base_path = str((Path(repo_or_dir) / model_ref).resolve())
        else:
            model_base_path = f"{repo_or_dir.rstrip('/')}/{model_ref.lstrip('/')}"

        key_output_dir = output_root / "models" / _sanitize_path_component(model_key)
        manifest = convert_model_weights(
            model_base_path=model_base_path,
            output_dir=key_output_dir,
            dtype=dtype,
            force=force,
        )
        manifests[model_key] = manifest

    manifest_path = output_root / "conversion_manifest.json"
    serialized_manifest = {
        "repo_or_dir": repo_or_dir,
        "pipeline_config_path": str(pipeline_config_path),
        "config_file": config_file,
        "dtype": str(_normalize_float_dtype(dtype)),
        "models": {key: asdict(manifest) for key, manifest in manifests.items()},
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(serialized_manifest, handle, sort_keys=True, indent=2)
        handle.write("\n")

    return manifests


def _normalize_float_dtype(dtype: str) -> np.dtype:
    """Validate the requested float dtype and return a NumPy dtype object."""

    try:
        target_dtype = np.dtype(dtype)
    except TypeError as exc:
        raise ValueError(f"Unsupported dtype '{dtype}'.") from exc

    if target_dtype.kind != "f":
        raise ValueError(
            f"dtype must be a floating-point type, got '{dtype}' ({target_dtype})."
        )
    return target_dtype


def _to_numpy_array(value: Any, key: str) -> np.ndarray:
    """Convert one tensor-like value to ``np.ndarray`` with clear errors."""

    if isinstance(value, np.ndarray):
        return value

    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach()
    if hasattr(value, "cpu") and callable(value.cpu):
        value = value.cpu()
    if hasattr(value, "numpy") and callable(value.numpy):
        value = value.numpy()

    try:
        return np.asarray(value)
    except Exception as exc:  # pragma: no cover - defensive path
        raise TypeError(
            f"Tensor '{key}' could not be converted to numpy array from type {type(value)!r}."
        ) from exc


def _read_npz_stats(npz_path: Path) -> Tuple[int, int]:
    """Read existing NPZ tensor count and total parameter count."""

    try:
        with np.load(npz_path) as loaded:
            tensor_names = sorted(loaded.files)
            total_params = sum(int(loaded[name].size) for name in tensor_names)
            return len(tensor_names), total_params
    except Exception as exc:
        raise RuntimeError(
            f"Failed to inspect existing npz file '{npz_path}'. Use force=True to overwrite."
        ) from exc


def _save_deterministic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Write deterministic NPZ bytes (stable key order, fixed ZIP metadata)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for key in sorted(arrays.keys()):
            value = np.ascontiguousarray(arrays[key])

            npy_buffer = io.BytesIO()
            np.lib.format.write_array(npy_buffer, value, allow_pickle=False)

            info = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            info.create_system = 3
            archive.writestr(info, npy_buffer.getvalue())


def _load_safetensors_numpy(path: Path) -> Dict[str, np.ndarray]:
    """Load safetensors into a plain ``dict[str, np.ndarray]`` sorted by key."""

    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - depends on runtime env
        raise ModuleNotFoundError(
            "safetensors is required for weight conversion. Install with `pip install safetensors`."
        ) from exc

    tensors: Dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="np", device="cpu") as handle:
        for key in sorted(handle.keys()):
            tensors[key] = np.asarray(handle.get_tensor(key))
    return tensors


def _resolve_pipeline_config(repo_or_dir: str, config_file: str) -> Tuple[Path, bool]:
    """Resolve a pipeline config path from local dir or Hugging Face repo."""

    local_candidate = Path(repo_or_dir) / config_file
    if local_candidate.exists():
        return local_candidate.resolve(), True

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - depends on runtime env
        raise ModuleNotFoundError(
            "huggingface_hub is required to download remote pipeline configs. "
            "Install with `pip install huggingface_hub`, or pass a local path."
        ) from exc

    try:
        downloaded_path = hf_hub_download(repo_id=repo_or_dir, filename=config_file)
    except Exception as exc:
        raise FileNotFoundError(
            f"Could not resolve pipeline config '{config_file}' from local path "
            f"'{local_candidate}' or Hugging Face repo '{repo_or_dir}'."
        ) from exc

    return Path(downloaded_path), False


def _resolve_model_files(model_base_path: str) -> Tuple[Path, Optional[Path]]:
    """Resolve model ``.safetensors`` and optional ``.json`` config from local/HF."""

    local_weights, local_config = _resolve_local_model_files(model_base_path)
    if local_weights is not None:
        return local_weights, local_config

    repo_id, model_subpath = _split_hf_model_base(model_base_path)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - depends on runtime env
        raise ModuleNotFoundError(
            "huggingface_hub is required to download remote model weights. "
            "Install with `pip install huggingface_hub`, or pass a local model path."
        ) from exc

    weights_file = hf_hub_download(repo_id=repo_id, filename=f"{model_subpath}.safetensors")

    config_path: Optional[Path] = None
    try:
        config_file = hf_hub_download(repo_id=repo_id, filename=f"{model_subpath}.json")
        config_path = Path(config_file)
    except Exception:
        config_path = None

    return Path(weights_file), config_path


def _resolve_local_model_files(
    model_base_path: str,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolve local model files if they exist."""

    base = Path(model_base_path)
    if base.suffix == ".safetensors":
        weights_path = base
        config_path = base.with_suffix(".json")
        if weights_path.exists():
            return weights_path.resolve(), config_path.resolve() if config_path.exists() else None
        return None, None

    weights_path = Path(f"{model_base_path}.safetensors")
    config_path = Path(f"{model_base_path}.json")
    if weights_path.exists():
        return weights_path.resolve(), config_path.resolve() if config_path.exists() else None

    return None, None


def _split_hf_model_base(model_base_path: str) -> Tuple[str, str]:
    """Split `<org>/<repo>/<model_subpath>` into repo ID and model subpath."""

    normalized = model_base_path.strip("/")
    parts = [p for p in normalized.split("/") if p]
    if len(parts) < 3:
        raise FileNotFoundError(
            f"Could not find local model weights for '{model_base_path}'. "
            "Expected local '<path>.safetensors' (or '<path>.json' optionally), "
            "or a remote path formatted as '<org>/<repo>/<model_subpath>'."
        )

    repo_id = "/".join(parts[:2])
    model_subpath = "/".join(parts[2:])
    return repo_id, model_subpath


def _stable_output_stem(model_base_path: str) -> str:
    """Generate a stable, collision-resistant output stem from model reference."""

    normalized = model_base_path.replace("\\", "/").strip("/")
    stem = Path(normalized).name or "model"
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    return f"{_sanitize_path_component(stem)}-{digest}"


def _sanitize_path_component(value: str) -> str:
    """Convert arbitrary text into a filesystem-safe path component."""

    sanitized = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)
    sanitized = sanitized.strip("._")
    return sanitized or "item"
