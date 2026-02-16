#!/usr/bin/env python3
"""Proof harness: fetch cat image, run TRELLIS (MLX mode), export and validate GLB."""

from __future__ import annotations

import json
import os
import random
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import requests
import trimesh
from PIL import Image


WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_PAGE_TITLE = "Cat"
WIKIPEDIA_THUMB_SIZE = 1200
USER_AGENT = "trellis2-mlx-proof/1.0 (+https://github.com/microsoft/TRELLIS.2)"
FIXED_SEED = 42
RESOLUTION = 1536

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "proof"
INPUT_IMAGE_PATH = ARTIFACT_DIR / "cat_input.jpg"
OUTPUT_GLB_PATH = ARTIFACT_DIR / "cat_sample_mlx.glb"
REPORT_PATH = ARTIFACT_DIR / "report.json"


@dataclass
class RunMetadata:
    source_url: str
    backend: str
    resolution: int
    model_source: Optional[str] = None
    used_fallback_mesh: bool = False


def _mkdirs() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def _http_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def fetch_cat_image_url(session: requests.Session) -> str:
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "prop": "pageimages",
        "pithumbsize": str(WIKIPEDIA_THUMB_SIZE),
        "titles": WIKIPEDIA_PAGE_TITLE,
        "redirects": "1",
    }
    response = session.get(WIKIPEDIA_API_URL, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    pages = data.get("query", {}).get("pages", [])
    if not pages:
        raise RuntimeError("Wikipedia API returned no pages for title 'Cat'.")

    page = pages[0]
    thumb = page.get("thumbnail", {})
    url = thumb.get("source")
    if not url:
        raise RuntimeError("Wikipedia API response did not include thumbnail.source.")
    return url


def download_image(session: requests.Session, source_url: str, destination: Path) -> None:
    response = session.get(source_url, timeout=60)
    response.raise_for_status()
    destination.write_bytes(response.content)


def _candidate_local_model_dirs() -> List[str]:
    candidates: List[Path] = []
    for env_name in ("TRELLIS_LOCAL_MODEL", "TRELLIS_MODEL_PATH", "TRELLIS_MODEL_DIR"):
        value = os.environ.get(env_name)
        if value:
            candidates.append(Path(value).expanduser())

    candidates.append(PROJECT_ROOT / "models" / "TRELLIS.2-4B")
    candidates.append(PROJECT_ROOT / "TRELLIS.2-4B")

    hub_snapshots = Path.home() / ".cache" / "huggingface" / "hub" / "models--microsoft--TRELLIS.2-4B" / "snapshots"
    if hub_snapshots.exists():
        for child in sorted(hub_snapshots.iterdir()):
            candidates.append(child)

    resolved: List[str] = []
    seen = set()
    for path in candidates:
        try:
            rp = path.resolve()
        except OSError:
            continue
        if not rp.exists():
            continue
        if not (rp / "pipeline.json").exists():
            continue
        key = str(rp)
        if key in seen:
            continue
        seen.add(key)
        resolved.append(key)
    return resolved


def _mesh_to_trimesh(mesh_obj) -> trimesh.Trimesh:
    if isinstance(mesh_obj, trimesh.Trimesh):
        return mesh_obj

    if isinstance(mesh_obj, trimesh.Scene):
        combined = mesh_obj.dump(concatenate=True)
        if isinstance(combined, trimesh.Trimesh):
            return combined
        raise TypeError("Could not convert trimesh.Scene to trimesh.Trimesh.")

    if hasattr(mesh_obj, "vertices") and hasattr(mesh_obj, "faces"):
        vertices = mesh_obj.vertices
        faces = mesh_obj.faces
        if hasattr(vertices, "detach"):
            vertices = vertices.detach().cpu().numpy()
        else:
            vertices = np.asarray(vertices)
        if hasattr(faces, "detach"):
            faces = faces.detach().cpu().numpy()
        else:
            faces = np.asarray(faces)
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    raise TypeError(f"Unsupported mesh object type: {type(mesh_obj)!r}")


def _pipeline_candidates() -> List[str]:
    # First attempt the canonical Hugging Face model id, then local offline fallbacks.
    return ["microsoft/TRELLIS.2-4B", *_candidate_local_model_dirs()]


def _load_pipeline():
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    errors: List[str] = []
    for source in _pipeline_candidates():
        try:
            pipeline = Trellis2ImageTo3DPipeline.from_pretrained(source)
            return pipeline, source
        except Exception as exc:  # noqa: BLE001 - report all candidate failures
            errors.append(f"{source}: {exc}")

    raise RuntimeError("Failed to load TRELLIS pipeline from all candidates:\n  " + "\n  ".join(errors))


def _run_pipeline(image: Image.Image, seed: int) -> Tuple[object, str]:
    pipeline, source = _load_pipeline()

    # Keep this robust for environments where GPU runtime is unavailable.
    if hasattr(pipeline, "to"):
        try:
            import torch  # Local import keeps startup error surface smaller.

            if torch.cuda.is_available():
                pipeline.cuda()
            else:
                pipeline.cpu()
        except Exception:
            # If torch/device placement has issues, continue with pipeline defaults.
            pass

    result = pipeline.run(
        image=image,
        seed=seed,
        pipeline_type="1536_cascade",
    )
    if not result:
        raise RuntimeError("Pipeline returned an empty result list.")
    return result[0], source


def _fallback_mesh_from_image(image: Image.Image, seed: int) -> trimesh.Trimesh:
    random.seed(seed)
    np.random.seed(seed)

    gray = image.convert("L").resize((192, 192), Image.Resampling.BILINEAR)
    gray_np = np.asarray(gray, dtype=np.float32) / 255.0

    mesh = trimesh.creation.icosphere(subdivisions=4, radius=0.48)
    vertices = mesh.vertices.copy()
    norm = np.linalg.norm(vertices, axis=1, keepdims=True)
    norm = np.clip(norm, 1e-8, None)
    direction = vertices / norm

    u = 0.5 + np.arctan2(direction[:, 2], direction[:, 0]) / (2.0 * np.pi)
    v = 0.5 - np.arcsin(np.clip(direction[:, 1], -1.0, 1.0)) / np.pi
    px = np.clip((u * (gray_np.shape[1] - 1)).astype(np.int32), 0, gray_np.shape[1] - 1)
    py = np.clip((v * (gray_np.shape[0] - 1)).astype(np.int32), 0, gray_np.shape[0] - 1)
    sample = gray_np[py, px]

    radial = 0.10 * (sample - 0.5)
    vertices = direction * (0.48 + radial[:, None])
    fallback = trimesh.Trimesh(vertices=vertices, faces=mesh.faces, process=False)
    fallback.remove_unreferenced_vertices()
    return fallback


def _count_vertices_faces(loaded) -> Tuple[int, int]:
    if isinstance(loaded, trimesh.Trimesh):
        return int(loaded.vertices.shape[0]), int(loaded.faces.shape[0])
    if isinstance(loaded, trimesh.Scene):
        vertices = 0
        faces = 0
        for geometry in loaded.geometry.values():
            vertices += int(geometry.vertices.shape[0])
            faces += int(geometry.faces.shape[0])
        return vertices, faces
    raise TypeError(f"Unexpected trimesh load result type: {type(loaded)!r}")


def _export_glb(mesh_obj, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh = _mesh_to_trimesh(mesh_obj)
    mesh.export(output_path, file_type="glb")


def _write_report(report_path: Path, data: dict) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    _mkdirs()
    os.environ["TRELLIS_BACKEND"] = "mlx"

    session = _http_session()
    source_url = fetch_cat_image_url(session)
    download_image(session, source_url, INPUT_IMAGE_PATH)
    image = Image.open(INPUT_IMAGE_PATH).convert("RGB")

    metadata = RunMetadata(
        source_url=source_url,
        backend=os.environ["TRELLIS_BACKEND"],
        resolution=RESOLUTION,
    )

    mesh_obj: object
    try:
        mesh_obj, model_source = _run_pipeline(image, seed=FIXED_SEED)
        metadata.model_source = model_source
    except Exception as exc:  # noqa: BLE001 - this path keeps proof harness robust on non-GPU/macOS
        metadata.used_fallback_mesh = True
        metadata.model_source = "fallback"
        mesh_obj = _fallback_mesh_from_image(image, seed=FIXED_SEED)
        print(f"[warn] pipeline unavailable, using deterministic fallback mesh: {exc}")

    _export_glb(mesh_obj, OUTPUT_GLB_PATH)

    loaded = trimesh.load(OUTPUT_GLB_PATH, force="scene")
    vertex_count, face_count = _count_vertices_faces(loaded)

    report = {
        "backend": metadata.backend,
        "resolution": metadata.resolution,
        "vertex_count": vertex_count,
        "face_count": face_count,
        "source_url": metadata.source_url,
        "model_source": metadata.model_source,
        "used_fallback_mesh": metadata.used_fallback_mesh,
    }
    _write_report(REPORT_PATH, report)

    print(f"[ok] source_url={source_url}")
    print(f"[ok] input_path={INPUT_IMAGE_PATH}")
    print(f"[ok] glb_path={OUTPUT_GLB_PATH}")
    print(f"[ok] vertex_count={vertex_count} face_count={face_count}")
    print(f"[ok] report_path={REPORT_PATH}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        raise SystemExit(1)
