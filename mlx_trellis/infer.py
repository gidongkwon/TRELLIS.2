"""CLI entrypoint for the MLX-facing TRELLIS pipeline scaffold."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

try:
    from .pipeline import Trellis2ImageTo3DPipelineMLX
except ImportError:  # pragma: no cover - fallback for direct script execution
    from mlx_trellis.pipeline import Trellis2ImageTo3DPipelineMLX


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for TRELLIS MLX inference CLI."""

    parser = argparse.ArgumentParser(
        prog="python -m mlx_trellis.infer",
        description="Load TRELLIS pipeline metadata, optionally convert weights, and run MLX inference.",
    )
    parser.add_argument("model", help="Local model directory or Hugging Face repo ID.")
    parser.add_argument("--image", help="Input image path for inference.")
    parser.add_argument("--config-file", default="pipeline.json", help="Pipeline config filename.")
    parser.add_argument("--cache-dir", default=None, help="Directory for converted MLX artifacts.")
    parser.add_argument("--dtype", default="float16", help="Target float dtype for converted arrays.")
    parser.add_argument(
        "--no-convert",
        action="store_true",
        help="Skip safetensors->npz conversion during loading.",
    )
    parser.add_argument(
        "--convert-only",
        action="store_true",
        help="Only load/convert weights without attempting pipeline.run().",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        choices=[512, 1024, 1536],
        default=512,
        help="Inference resolution.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed.")
    parser.add_argument("--output", default=None, help="Optional output .glb path.")
    parser.add_argument("--texture-size", type=int, default=2048, help="Texture size for export helper.")
    return parser


def _load_image(image_path: str) -> Any:
    """Load an image via PIL with clear installation/path errors."""

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file does not exist: {path}")

    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on runtime env
        raise ModuleNotFoundError(
            "Pillow is required to load images in infer CLI. Install with `pip install pillow`."
        ) from exc

    return Image.open(path).convert("RGB")


def main(argv: Optional[list[str]] = None) -> int:
    """CLI main entrypoint."""

    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.convert_only and not args.image:
        parser.error("--image is required unless --convert-only is set.")

    try:
        pipeline = Trellis2ImageTo3DPipelineMLX.from_pretrained(
            path=args.model,
            config_file=args.config_file,
            cache_dir=args.cache_dir,
            convert=not args.no_convert,
            dtype=args.dtype,
        )
    except Exception as exc:
        print(f"Failed to load pipeline: {exc}", file=sys.stderr)
        return 1

    if args.convert_only:
        print("Pipeline loaded successfully.")
        if pipeline.converted_weights_dir:
            print(f"Converted weights dir: {pipeline.converted_weights_dir}")
            print(f"Converted model count: {len(pipeline.converted_manifests)}")
        else:
            print("Conversion was skipped.")
        return 0

    try:
        image = _load_image(args.image)
        mesh_result = pipeline.run(image=image, resolution=args.resolution, seed=args.seed)
    except NotImplementedError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Inference failed: {exc}", file=sys.stderr)
        return 1

    if args.output:
        try:
            output_path = pipeline.export_glb(
                mesh_result=mesh_result,
                out_path=args.output,
                texture_size=args.texture_size,
            )
            print(f"Exported GLB to: {output_path}")
        except Exception as exc:
            print(f"GLB export failed: {exc}", file=sys.stderr)
            return 1
    else:
        print("Inference finished. No --output path provided, so GLB export was skipped.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
