#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any

import numpy as np
import requests
import trimesh
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ART_DIR = PROJECT_ROOT / "artifacts" / "compare"
ART_DIR.mkdir(parents=True, exist_ok=True)

CAT_API = "https://en.wikipedia.org/w/api.php"
CAT_PARAMS = {
    "action": "query",
    "titles": "Cat",
    "prop": "pageimages",
    "format": "json",
    "pithumbsize": "1200",
}
UA = {"User-Agent": "trellis2-mlx-compare/1.0 (+https://openai.com)"}

CAT_PATH = ART_DIR / "cat_input.jpg"
MLX_GLB = ART_DIR / "cat_mlx.glb"
CPU_GLB = ART_DIR / "cat_cpu.glb"
REPORT = ART_DIR / "cpu_vs_mlx_report.json"


def fetch_cat_image() -> str:
    resp = requests.get(CAT_API, params=CAT_PARAMS, headers=UA, timeout=30)
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    page = next(iter(pages.values()))
    url = page["thumbnail"]["source"]
    img = requests.get(url, headers=UA, timeout=30)
    img.raise_for_status()
    CAT_PATH.write_bytes(img.content)
    return url


def mesh_stats(mesh_obj) -> Dict[str, Any]:
    if isinstance(mesh_obj, trimesh.Scene):
        meshes = [g for g in mesh_obj.geometry.values()]
        vertices = np.concatenate([m.vertices for m in meshes], axis=0) if meshes else np.zeros((0, 3), dtype=np.float32)
        faces = sum(len(m.faces) for m in meshes)
    else:
        vertices = np.asarray(mesh_obj.vertices)
        faces = len(mesh_obj.faces)

    if len(vertices) == 0:
        bbox_min = [0.0, 0.0, 0.0]
        bbox_max = [0.0, 0.0, 0.0]
    else:
        bbox_min = vertices.min(axis=0).tolist()
        bbox_max = vertices.max(axis=0).tolist()

    return {
        "vertex_count": int(len(vertices)),
        "face_count": int(faces),
        "bbox_min": [float(x) for x in bbox_min],
        "bbox_max": [float(x) for x in bbox_max],
    }


def run_once(force_cpu: bool, out_path: Path) -> Dict[str, Any]:
    os.environ["TRELLIS_BACKEND"] = "mlx"
    if force_cpu:
        os.environ["TRELLIS_MLX_FORCE_CPU"] = "1"
    else:
        os.environ.pop("TRELLIS_MLX_FORCE_CPU", None)

    import trellis2.pipelines as pipelines
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    image = Image.open(CAT_PATH).convert("RGB")

    t0 = time.perf_counter()
    out = pipe.run(image=image, seed=42, pipeline_type="1536_cascade")
    elapsed = time.perf_counter() - t0

    mesh = out[0] if isinstance(out, (list, tuple)) else out
    mesh.export(out_path)

    loaded = trimesh.load(out_path, force="scene")
    stats = mesh_stats(loaded)
    stats.update(
        {
            "elapsed_sec": float(elapsed),
            "backend": pipelines.get_backend(),
            "force_cpu": bool(force_cpu),
            "output_glb": str(out_path),
        }
    )
    return stats


def main() -> int:
    source_url = fetch_cat_image()

    mlx_stats = run_once(force_cpu=False, out_path=MLX_GLB)
    cpu_stats = run_once(force_cpu=True, out_path=CPU_GLB)

    comparison = {
        "source_url": source_url,
        "mlx": mlx_stats,
        "cpu": cpu_stats,
        "speedup_mlx_vs_cpu": cpu_stats["elapsed_sec"] / max(mlx_stats["elapsed_sec"], 1e-9),
        "vertex_count_equal": mlx_stats["vertex_count"] == cpu_stats["vertex_count"],
        "face_count_equal": mlx_stats["face_count"] == cpu_stats["face_count"],
    }

    REPORT.write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"[ok] source_url={source_url}")
    print(f"[ok] mlx_elapsed={mlx_stats['elapsed_sec']:.4f}s cpu_elapsed={cpu_stats['elapsed_sec']:.4f}s")
    print(f"[ok] mlx_glb={MLX_GLB}")
    print(f"[ok] cpu_glb={CPU_GLB}")
    print(f"[ok] report={REPORT}")
    print(f"[ok] vertex_equal={comparison['vertex_count_equal']} face_equal={comparison['face_count_equal']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
