# Apple Silicon / MLX Status

This repository now includes a **local-first MLX hardware-accelerated compatibility backend** in `mlx_trellis/` plus a **CPU GLB export fallback** in `o_voxel.postprocess.to_glb(..., backend='cpu')`.

## Implemented Now

- `mlx_trellis/` package runtime:
  - `Trellis2ImageTo3DPipelineMLX` runnable image-to-3D pipeline
  - `Trellis2TexturingPipelineMLX` runnable texturing pipeline
  - deterministic weight conversion helpers
  - inference/export CLI entrypoint
- Weight conversion CLI:
  - `tools/convert_weights_to_mlx.py`
- CUDA-free GLB export path:
  - `o_voxel.postprocess.to_glb(..., backend='cpu')`
  - CUDA imports are now lazy and only required for `backend='cuda'`
- App wiring:
  - `app.py` passes backend selection into GLB extraction (`cuda` when available, `cpu` fallback)

## Backend Routing (`trellis2.pipelines`)

`trellis2.pipelines` now supports `TRELLIS_BACKEND` with:

- `auto` (default): `cuda` -> `mlx` -> `cpu`
- `cuda`
- `mlx`
- `cpu`

Force MLX class routing:

```bash
TRELLIS_BACKEND=mlx python example.py
TRELLIS_BACKEND=mlx python example_texturing.py
```

## Convert Weights for MLX (Local)

```bash
python tools/convert_weights_to_mlx.py <repo_or_dir> <output_dir> \
  --config-file pipeline.json \
  --dtype float16
```

Examples:

```bash
python tools/convert_weights_to_mlx.py microsoft/TRELLIS.2-4B ~/.cache/trellis2_mlx
python tools/convert_weights_to_mlx.py /path/to/local/TRELLIS.2 ~/.cache/trellis2_mlx
```

## MLX CLI

Conversion-only check:

```bash
PYTHONPATH=. python -m mlx_trellis.infer microsoft/TRELLIS.2-4B --convert-only
```

Full inference command:

```bash
PYTHONPATH=. python -m mlx_trellis.infer microsoft/TRELLIS.2-4B \
  --image assets/example_image/T.png \
  --output sample.glb
```

## Current Limitations

- The MLX backend is a compatibility runtime and does not guarantee numerical parity with CUDA TRELLIS outputs.
- MLX compatibility surface validates resolutions `512`, `1024`, and `1536` (including `pipeline_type='1536_cascade'` mapping).
- CPU GLB backend is for compatibility and correctness, not CUDA-level performance.
- The existing Gradio demo (`app.py`) remains CUDA-oriented.

## Cat Mesh Proof Command

Run the proof harness to fetch a cat image from Wikipedia, attempt MLX-mode TRELLIS inference at `1536`, export a GLB, validate it with `trimesh`, and write a JSON report:

```bash
PYTHONPATH=. python scripts/prove_mlx_cat_mesh.py
```

Successful run artifacts are written to:

- `artifacts/proof/cat_input.jpg`
- `artifacts/proof/cat_sample_mlx.glb`
- `artifacts/proof/report.json`

## Proper Fork Workflow

Use your fork as `origin`, track upstream, and work on a feature branch:

```bash
gh repo fork microsoft/TRELLIS.2 --clone --remote
cd TRELLIS.2
git checkout -b feat/full-mlx-inference-compare
git push -u origin feat/full-mlx-inference-compare
```

## HF Weight Preflight

Run the Hugging Face weight preflight check before conversion/inference:

```bash
python scripts/preflight_hf_weights.py
```

## Local Asset Full-Stack Compare

Run the local full-stack CPU vs MLX comparison:

```bash
python scripts/compare_full_stack_cpu_vs_mlx_local_assets.py
```

Selected local assets:

- `assets/example_image/0a34fae7ba57cb8870df5325b9c30ea474def1b0913c19c596655b85a79fdee4.webp`
- `assets/example_image/0e4984a9b3765ce80e9853443f9319ecedf90885c74b56cccfebc09402740f8a.webp`

Report output path:

- `artifacts/compare_full_local/report.json`
