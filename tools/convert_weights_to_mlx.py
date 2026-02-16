#!/usr/bin/env python3
"""CLI wrapper for deterministic TRELLIS safetensors -> NPZ conversion."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repository root is importable when this script is run directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlx_trellis.weights import convert_pipeline_weights


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        prog="tools/convert_weights_to_mlx.py",
        description="Convert TRELLIS pipeline safetensors to deterministic NumPy NPZ files.",
    )
    parser.add_argument("repo_or_dir", help="Local model directory or Hugging Face repo ID.")
    parser.add_argument("output_dir", help="Output directory for converted weights.")
    parser.add_argument("--config-file", default="pipeline.json", help="Pipeline config filename.")
    parser.add_argument("--dtype", default="float16", help="Target float dtype for floating tensors.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing converted outputs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run conversion CLI."""

    args = build_parser().parse_args(argv)

    try:
        manifests = convert_pipeline_weights(
            repo_or_dir=args.repo_or_dir,
            output_dir=args.output_dir,
            config_file=args.config_file,
            dtype=args.dtype,
            force=args.force,
        )
    except Exception as exc:
        print(f"Conversion failed: {exc}", file=sys.stderr)
        return 1

    print(f"Converted {len(manifests)} model(s) into: {args.output_dir}")
    for model_key in sorted(manifests.keys()):
        manifest = manifests[model_key]
        print(
            f"- {model_key}: {manifest.output_weights_path} "
            f"(tensors={manifest.tensor_count}, params={manifest.parameter_count})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
