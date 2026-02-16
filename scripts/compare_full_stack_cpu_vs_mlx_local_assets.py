#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
import trimesh
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_ID = "microsoft/TRELLIS.2-4B"
PIPELINE_TYPE = "1536_cascade"
SEED = 42

ASSET_DIR = PROJECT_ROOT / "assets" / "example_image"
ASSET_NAMES = [
    "0a34fae7ba57cb8870df5325b9c30ea474def1b0913c19c596655b85a79fdee4.webp",
    "0e4984a9b3765ce80e9853443f9319ecedf90885c74b56cccfebc09402740f8a.webp",
]

ART_DIR = PROJECT_ROOT / "artifacts" / "compare_full_local"
REPORT_PATH = ART_DIR / "report.json"


def _set_backend_env(force_cpu: bool) -> Dict[str, str]:
    os.environ["TRELLIS_BACKEND"] = "mlx"
    if force_cpu:
        os.environ["TRELLIS_MLX_FORCE_CPU"] = "1"
    else:
        os.environ.pop("TRELLIS_MLX_FORCE_CPU", None)

    return {
        "TRELLIS_BACKEND": os.environ.get("TRELLIS_BACKEND", ""),
        "TRELLIS_MLX_FORCE_CPU": os.environ.get("TRELLIS_MLX_FORCE_CPU", ""),
    }


def _mlx_runtime_indicator() -> Optional[bool]:
    try:
        from mlx_trellis.pipeline import _resolve_mx_backend
    except Exception:
        return None

    try:
        _mx, using_mlx = _resolve_mx_backend()
    except Exception:
        return None
    return bool(using_mlx)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _mesh_stats(mesh_obj: Any) -> Dict[str, Any]:
    if isinstance(mesh_obj, trimesh.Scene):
        meshes = list(mesh_obj.geometry.values())
        vertices = (
            np.concatenate([np.asarray(m.vertices) for m in meshes], axis=0)
            if meshes
            else np.zeros((0, 3), dtype=np.float32)
        )
        face_count = sum(int(len(m.faces)) for m in meshes)
    else:
        vertices = np.asarray(mesh_obj.vertices)
        face_count = int(len(mesh_obj.faces))

    if len(vertices) == 0:
        bbox_min = [0.0, 0.0, 0.0]
        bbox_max = [0.0, 0.0, 0.0]
    else:
        bbox_min = vertices.min(axis=0).tolist()
        bbox_max = vertices.max(axis=0).tolist()

    return {
        "vertex_count": int(len(vertices)),
        "face_count": int(face_count),
        "bbox_min": [float(v) for v in bbox_min],
        "bbox_max": [float(v) for v in bbox_max],
    }


def _load_validated_glb(path: Path) -> Dict[str, Any]:
    try:
        loaded = trimesh.load(path, force="scene")
    except Exception as exc:
        raise RuntimeError(f"Failed to load GLB '{path}': {exc}") from exc

    stats = _mesh_stats(loaded)
    if stats["vertex_count"] <= 0 or stats["face_count"] <= 0:
        raise RuntimeError(
            f"GLB '{path}' loaded but has invalid geometry stats: "
            f"vertices={stats['vertex_count']} faces={stats['face_count']}"
        )
    stats["sha256"] = _sha256(path)
    stats["bytes"] = int(path.stat().st_size)
    return stats


def _extract_primary_mesh(result: Any) -> Any:
    if isinstance(result, (list, tuple)):
        if not result:
            raise RuntimeError("Pipeline returned an empty list/tuple.")
        return result[0]
    return result


def _export_glb(mesh_obj: Any, out_path: Path, pipeline_obj: Any) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(mesh_obj, "export"):
        try:
            mesh_obj.export(str(out_path), extension_webp=True)
        except TypeError:
            mesh_obj.export(str(out_path))
    elif hasattr(pipeline_obj, "export_glb"):
        pipeline_obj.export_glb(mesh_obj, str(out_path))
    else:
        raise TypeError(f"Unsupported mesh type for GLB export: {type(mesh_obj)!r}")


def _bbox_equal(a: Mapping[str, Any], b: Mapping[str, Any], atol: float = 1e-6) -> bool:
    a_min = np.asarray(a["bbox_min"], dtype=np.float64)
    b_min = np.asarray(b["bbox_min"], dtype=np.float64)
    a_max = np.asarray(a["bbox_max"], dtype=np.float64)
    b_max = np.asarray(b["bbox_max"], dtype=np.float64)
    return bool(np.allclose(a_min, b_min, atol=atol) and np.allclose(a_max, b_max, atol=atol))


def _run_for_asset_mode(asset_path: Path, *, mode_name: str, force_cpu: bool, expect_mlx_runtime: bool) -> Dict[str, Any]:
    env_flags = _set_backend_env(force_cpu=force_cpu)
    runtime_using_mlx = _mlx_runtime_indicator()

    if runtime_using_mlx is not None and runtime_using_mlx != expect_mlx_runtime:
        expectation = "mlx runtime" if expect_mlx_runtime else "cpu fallback runtime"
        observed = "mlx runtime" if runtime_using_mlx else "cpu fallback runtime"
        raise RuntimeError(
            f"Unexpected MLX runtime for mode '{mode_name}': expected {expectation}, observed {observed}."
        )

    import trellis2.pipelines as trellis_pipelines
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, Trellis2TexturingPipeline

    resolved_backend = trellis_pipelines.get_backend()
    if resolved_backend != "mlx":
        raise RuntimeError(
            f"Mode '{mode_name}' resolved backend '{resolved_backend}', expected 'mlx'."
        )

    t_load_start = time.perf_counter()
    image_pipeline = Trellis2ImageTo3DPipeline.from_pretrained(MODEL_ID)
    texturing_pipeline = Trellis2TexturingPipeline.from_pretrained(
        MODEL_ID,
        config_file="texturing_pipeline.json",
    )
    load_elapsed = time.perf_counter() - t_load_start

    with Image.open(asset_path) as pil_image:
        image = pil_image.convert("RGB")

    t_shape_start = time.perf_counter()
    image_result = image_pipeline.run(
        image=image,
        seed=SEED,
        pipeline_type=PIPELINE_TYPE,
    )
    shape_mesh = _extract_primary_mesh(image_result)
    shape_elapsed = time.perf_counter() - t_shape_start

    stem = asset_path.stem
    shape_glb = ART_DIR / f"{stem}_{mode_name}_shape.glb"
    _export_glb(shape_mesh, shape_glb, image_pipeline)
    shape_glb_stats = _load_validated_glb(shape_glb)

    t_tex_start = time.perf_counter()
    try:
        textured_output = texturing_pipeline.run(shape_mesh, image, seed=SEED)
    except NotImplementedError as exc:
        raise RuntimeError(
            f"Texturing pipeline used a fallback/not-implemented path in mode '{mode_name}': {exc}"
        ) from exc
    texturing_elapsed = time.perf_counter() - t_tex_start

    textured_glb = ART_DIR / f"{stem}_{mode_name}_textured.glb"
    _export_glb(textured_output, textured_glb, texturing_pipeline)
    textured_glb_stats = _load_validated_glb(textured_glb)

    return {
        "mode": mode_name,
        "timings_sec": {
            "pipeline_load": float(load_elapsed),
            "image_to_3d": float(shape_elapsed),
            "texturing": float(texturing_elapsed),
            "total": float(load_elapsed + shape_elapsed + texturing_elapsed),
        },
        "flags": {
            "env": env_flags,
            "resolved_backend": resolved_backend,
            "runtime_indicator_present": runtime_using_mlx is not None,
            "runtime_using_mlx": runtime_using_mlx,
            "expect_mlx_runtime": bool(expect_mlx_runtime),
            "fallback_path_detected": (runtime_using_mlx is False),
            "fallback_path_expected": (not expect_mlx_runtime),
        },
        "pipelines": {
            "image_pipeline_class": f"{type(image_pipeline).__module__}.{type(image_pipeline).__name__}",
            "texturing_pipeline_class": f"{type(texturing_pipeline).__module__}.{type(texturing_pipeline).__name__}",
        },
        "outputs": {
            "shape_glb": str(shape_glb),
            "textured_glb": str(textured_glb),
            "shape_stats": shape_glb_stats,
            "textured_stats": textured_glb_stats,
        },
    }


def main() -> int:
    ART_DIR.mkdir(parents=True, exist_ok=True)

    assets = [ASSET_DIR / name for name in ASSET_NAMES]
    for asset in assets:
        if not asset.exists():
            print(f"[error] missing asset file: {asset}", file=sys.stderr)
            return 2

    mode_specs = [
        {"mode_name": "mlx", "force_cpu": False, "expect_mlx_runtime": True},
        {"mode_name": "cpu_baseline", "force_cpu": True, "expect_mlx_runtime": False},
    ]

    report_assets = []
    for asset in assets:
        print(f"[info] asset={asset.name}")
        mode_runs: Dict[str, Dict[str, Any]] = {}
        for spec in mode_specs:
            mode_name = spec["mode_name"]
            print(f"[info] mode={mode_name} start")
            mode_runs[mode_name] = _run_for_asset_mode(asset, **spec)
            print(
                "[ok] "
                f"mode={mode_name} "
                f"shape={mode_runs[mode_name]['outputs']['shape_glb']} "
                f"textured={mode_runs[mode_name]['outputs']['textured_glb']}"
            )

        mlx_shape = mode_runs["mlx"]["outputs"]["shape_stats"]
        cpu_shape = mode_runs["cpu_baseline"]["outputs"]["shape_stats"]
        mlx_tex = mode_runs["mlx"]["outputs"]["textured_stats"]
        cpu_tex = mode_runs["cpu_baseline"]["outputs"]["textured_stats"]

        equality = {
            "shape_vertex_count_equal": mlx_shape["vertex_count"] == cpu_shape["vertex_count"],
            "shape_face_count_equal": mlx_shape["face_count"] == cpu_shape["face_count"],
            "shape_bbox_equal": _bbox_equal(mlx_shape, cpu_shape),
            "textured_vertex_count_equal": mlx_tex["vertex_count"] == cpu_tex["vertex_count"],
            "textured_face_count_equal": mlx_tex["face_count"] == cpu_tex["face_count"],
            "textured_bbox_equal": _bbox_equal(mlx_tex, cpu_tex),
            "textured_sha256_equal": mlx_tex["sha256"] == cpu_tex["sha256"],
            "textured_bytes_equal": mlx_tex["bytes"] == cpu_tex["bytes"],
        }

        report_assets.append(
            {
                "asset": str(asset.relative_to(PROJECT_ROOT)),
                "modes": mode_runs,
                "equality": equality,
            }
        )

    report = {
        "model_id": MODEL_ID,
        "artifact_dir": str(ART_DIR),
        "seed": SEED,
        "pipeline_type": PIPELINE_TYPE,
        "assets": report_assets,
        "summary": {
            "asset_count": len(report_assets),
            "mode_count_per_asset": 2,
            "all_shape_vertex_count_equal": all(
                item["equality"]["shape_vertex_count_equal"] for item in report_assets
            ),
            "all_shape_face_count_equal": all(
                item["equality"]["shape_face_count_equal"] for item in report_assets
            ),
            "all_textured_vertex_count_equal": all(
                item["equality"]["textured_vertex_count_equal"] for item in report_assets
            ),
            "all_textured_face_count_equal": all(
                item["equality"]["textured_face_count_equal"] for item in report_assets
            ),
        },
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[ok] report={REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
